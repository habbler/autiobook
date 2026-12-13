"""http tts engine using openai-compatible speech api."""

import base64
import email.utils
import http.client
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TypeVar

import numpy as np
import soundfile as sf  # type: ignore
from tqdm import tqdm  # type: ignore

from .config import (
    DEEPINFRA_DIALECT_HOSTS,
    DEEPINFRA_VOICES_BASE,
    DEFAULT_TTS_DIALECT,
    DEFAULT_TTS_DIRECTION,
    DEFAULT_TTS_RESPONSE_FORMAT,
    GEMINI_DIALECT_HOSTS,
    GEMINI_MIME_TYPES,
    MAX_CHUNK_SIZE,
    OPENAI_DIALECT_HOSTS,
    SAMPLE_RATE,
    TTS_DIALECT_AUTO,
    TTS_DIALECT_DEEPINFRA,
    TTS_DIALECT_GEMINI,
    TTS_DIALECT_OPENAI,
    TTS_DIALECT_QWEN,
    TTS_DIRECTION_PREFIX,
    TTS_DIRECTION_TEMPLATE,
    TTS_FORMAT_PCM,
    TTS_FORMAT_WAV,
    TTS_HTTP_TIMEOUT,
    TTS_MAX_RETRIES,
    TTS_PRESET_VOICES,
    TTS_RETRY_DELAY,
    TTS_RETRY_STATUS,
    TTS_STREAM_BATCH_SIZE,
    active_seed,
)
from .utils import retry_with_backoff

T = TypeVar("T")

# voice cache: (api_base, ref_audio_path, ref_text) -> voice_id
_voice_cache: dict[tuple[str, str, str], str] = {}


def _is_unknown_voice(err: Exception, voice_id: str) -> bool:
    """true if the server rejected voice_id as one it does not know."""
    msg = str(err).lower()
    return "unknown voice" in msg and voice_id.lower() in msg


PCM_DTYPE = np.int16
PCM_FULL_SCALE = 32768.0
# frames per delta when streaming is requested without a configured size
STREAM_BATCH_FALLBACK = 16
# bytes per socket read when streaming raw pcm; ~0.17s of audio at 24khz s16
STREAM_READ_BYTES = 8192

# voices published for hosted models that expose no discovery endpoint, keyed
# by a substring of the model id. openrouter has no voices api at all, so
# --preset-voices would otherwise need every name supplied by hand.
KNOWN_VOICES = {
    "gemini": [
        "Zephyr",
        "Puck",
        "Charon",
        "Kore",
        "Fenrir",
        "Leda",
        "Orus",
        "Aoede",
        "Callirrhoe",
        "Autonoe",
        "Enceladus",
        "Iapetus",
        "Umbriel",
        "Algieba",
        "Despina",
        "Erinome",
        "Algenib",
        "Rasalgethi",
        "Laomedeia",
        "Achernar",
        "Alnilam",
        "Schedar",
        "Gacrux",
        "Pulcherrima",
        "Achird",
        "Zubenelgenubi",
        "Vindemiatrix",
        "Sadachbia",
        "Sadaltager",
        "Sulafat",
    ],
}


def known_voices(model: str) -> list[str]:
    """built-in preset voice names for a hosted model id, or [] if unknown."""
    name = model.lower()
    for key, voices in KNOWN_VOICES.items():
        if key in name:
            return list(voices)
    return []


@dataclass
class HTTPTTSConfig:
    """configuration for http tts engine."""

    api_base: str = "http://localhost:8080/v1"
    api_key: str = ""
    # which request subset the backend understands; see config.TTS_DIALECTS
    dialect: str = DEFAULT_TTS_DIALECT
    # "" resolves from the dialect: wav locally, pcm on hosted providers
    response_format: str = DEFAULT_TTS_RESPONSE_FORMAT
    # how delivery direction is conveyed; see config.TTS_DIRECTIONS
    direction: str = DEFAULT_TTS_DIRECTION
    # preset voices for backends that expose no /audio/voices endpoint
    voices: list[str] = field(default_factory=lambda: list(TTS_PRESET_VOICES))
    model: str = ""
    speaker: str = "default"
    language: str = "en"
    batch_size: int = 1
    chunk_size: int = MAX_CHUNK_SIZE
    temperature: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = None
    seed: int = field(default_factory=active_seed)
    # when > 0, streaming audio calls request live per-batch PCM deltas so
    # playback can begin before synthesis finishes. set via
    # AUTIOBOOK_TTS_STREAM_BATCH_SIZE; 0 disables streaming.
    stream_batch_size: int = TTS_STREAM_BATCH_SIZE

    # unused by http engine but accessed by pooling code
    compile_model: bool = False


def resolve_dialect(dialect: str, api_base: str) -> str:
    """resolve `auto` to a concrete dialect from the endpoint host.

    hosted providers accept only the strict openai subset and google speaks
    its own api; anything else is assumed to be the local qwen3-tts server,
    whose api is a superset of openai's.
    """
    if dialect != TTS_DIALECT_AUTO:
        return dialect
    host = urllib.parse.urlparse(api_base).hostname or ""
    if host in GEMINI_DIALECT_HOSTS:
        return TTS_DIALECT_GEMINI
    if host in DEEPINFRA_DIALECT_HOSTS:
        return TTS_DIALECT_DEEPINFRA
    return TTS_DIALECT_OPENAI if host in OPENAI_DIALECT_HOSTS else TTS_DIALECT_QWEN


def resolve_response_format(response_format: str, dialect: str) -> str:
    """speech response format, defaulted to what the dialect's servers emit."""
    if response_format:
        return response_format
    if dialect in (TTS_DIALECT_QWEN, TTS_DIALECT_DEEPINFRA):
        return TTS_FORMAT_WAV
    return TTS_FORMAT_PCM


def _auth_headers(api_key: str) -> dict[str, str]:
    """bearer auth for hosted backends; empty for an unauthenticated server."""
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def _gemini_audio(interaction: dict) -> bytes:
    """the audio an interactions api reply carries, decoded from base64.

    audio sits in the model_output steps' content blocks; the last block is
    the take, as the sdk's output_audio property reads it.
    """
    blocks = [
        block
        for step in interaction.get("steps") or []
        if isinstance(step, dict) and step.get("type") == "model_output"
        for block in step.get("content") or []
        if isinstance(block, dict) and block.get("type") == "audio"
    ]
    if not blocks or not blocks[-1].get("data"):
        status = interaction.get("status", "unknown")
        raise RuntimeError(f"gemini tts reply contained no audio (status {status})")
    return base64.b64decode(blocks[-1]["data"])


# transport failures urllib hands back rather than wraps: reset or refused
# sockets and timeouts (OSError), plus http.client's own framing errors.
# RemoteDisconnected comes straight out of getresponse() unwrapped, which is
# why nothing downstream ever caught a provider dropping the connection.
TRANSPORT_ERRORS = (OSError, http.client.HTTPException)


def _retry_after_seconds(err: Exception) -> float | None:
    """parse Retry-After header (seconds or HTTP-date) from an HTTPError."""
    if not isinstance(err, urllib.error.HTTPError) or not err.headers:
        return None
    raw = err.headers.get("Retry-After")
    if not raw:
        return None
    raw = raw.strip()
    try:
        return min(120.0, max(0.0, float(raw)))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return min(120.0, max(0.0, delta))
    except (TypeError, ValueError):
        return None


class _AdaptivePacer:
    """AIMD inter-request pacer for rate-limited TTS APIs.

    starts at 0s (zero overhead when no 429s occur). on HTTP 429, increases the
    minimum interval between requests multiplicatively (or to Retry-After if
    larger); after `recovery_streak` consecutive clean requests, gently probes
    faster to stay near the API's RPM ceiling without thrashing.
    """

    def __init__(
        self,
        initial_interval: float = 1.0,
        backoff_factor: float = 1.5,
        max_interval: float = 30.0,
        recovery_streak: int = 5,
    ) -> None:
        self.initial_interval = initial_interval
        self.backoff_factor = backoff_factor
        self.max_interval = max_interval
        self.recovery_streak = recovery_streak
        self.interval: float = 0.0
        self.last_request: float = 0.0
        self.clean_streak: int = 0

    def reset(self) -> None:
        self.interval = 0.0
        self.last_request = 0.0
        self.clean_streak = 0

    def wait(self) -> None:
        if self.interval > 0.0 and self.last_request > 0.0:
            remaining = (self.last_request + self.interval) - time.monotonic()
            if remaining > 0.0:
                time.sleep(remaining)
        self.last_request = time.monotonic()

    def on_rate_limit(self, retry_after: float | None = None) -> None:
        self.clean_streak = 0
        floor = retry_after or 0.0
        if self.interval <= 0.0:
            self.interval = min(self.max_interval, max(self.initial_interval, floor))
        else:
            self.interval = min(
                self.max_interval, max(self.interval * self.backoff_factor, floor)
            )

    def on_success(self) -> None:
        if self.interval <= 0.0:
            return
        self.clean_streak += 1
        if self.clean_streak >= self.recovery_streak:
            self.interval = max(0.0, self.interval * 0.85 - 0.1)
            self.clean_streak = 0


_pacer = _AdaptivePacer()


def _retryable(err: Exception) -> bool:
    """true for a failure another attempt might get past."""
    if isinstance(err, urllib.error.HTTPError):
        return err.code in TTS_RETRY_STATUS
    return isinstance(err, TRANSPORT_ERRORS)


def _request(
    attempt: Callable[[], T], retryable: Callable[[Exception], bool] = _retryable
) -> T:
    """run a request with adaptive pacing and backoff, surfacing http errors.

    the body is read only once the retries are spent: HTTPError.read() drains
    the response, and the status alone decides whether to send again.
    """
    _pacer.wait()
    saw_rate_limit = False

    def _delay_for(err: Exception, default_delay: float) -> float:
        nonlocal saw_rate_limit
        if isinstance(err, urllib.error.HTTPError) and err.code == 429:
            saw_rate_limit = True
            ra = _retry_after_seconds(err)
            _pacer.on_rate_limit(ra)
            return max(default_delay, ra or 0.0)
        return default_delay

    try:
        result = retry_with_backoff(
            attempt,
            TTS_MAX_RETRIES,
            TTS_RETRY_DELAY,
            retryable=retryable,
            report=tqdm.write,
            label="tts error",
            delay_for=_delay_for,
        )
        if not saw_rate_limit:
            _pacer.on_success()
        _pacer.last_request = time.monotonic()
        return result
    except urllib.error.HTTPError as e:
        error_body = e.read().decode(errors="replace")
        raise RuntimeError(f"http {e.code}: {error_body}") from e


def _json_request(
    url: str,
    body: dict,
    api_key: str,
    sse: bool = False,
    headers: dict[str, str] | None = None,
) -> urllib.request.Request:
    """a POST carrying a json body, optionally asking for an sse reply.

    `headers` carries auth for a provider that does not take a bearer token.
    """
    all_headers = {
        "Content-Type": "application/json",
        **_auth_headers(api_key),
        **(headers or {}),
    }
    if sse:
        all_headers["Accept"] = "text/event-stream"
    return urllib.request.Request(
        url, data=json.dumps(body).encode(), headers=all_headers
    )


def _get_json(
    url: str, api_key: str = "", headers: dict[str, str] | None = None
) -> dict:
    """GET url, return parsed json response."""
    req = urllib.request.Request(
        url, headers={**_auth_headers(api_key), **(headers or {})}
    )

    def attempt() -> dict:
        with urllib.request.urlopen(req, timeout=TTS_HTTP_TIMEOUT) as resp:
            parsed: dict = json.loads(resp.read())
            return parsed

    return _request(attempt)


def _read_sse(
    resp: Any, on_chunk: Any | None = None, cancel: Any | None = None
) -> tuple[bytes, dict, dict]:
    """parse an openai-compatible speech SSE stream off an open response.

    `speech.audio.delta` events carry base64 audio fragments, handed to
    on_chunk as they land, and a closing `speech.audio.done` carries optional
    usage/timings. each delta is decoded on its own: they are separately
    encoded, so joining the base64 first would trip over embedded padding.

    if `cancel` is a threading.Event and it becomes set, stops reading and
    closes the connection early (partial audio is still returned).
    """
    parts: list[bytes] = []
    usage: dict = {}
    timings: dict = {}
    current_event: str | None = None
    data_buffer: list[str] = []

    def dispatch() -> None:
        nonlocal current_event, data_buffer, usage, timings
        if not data_buffer and current_event is None:
            return
        event_name = current_event or "message"
        payload = "".join(data_buffer)
        current_event = None
        data_buffer = []
        if not payload or payload == "[DONE]":
            return
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            return
        audio = None
        if event_name == "speech.audio.delta":
            audio = obj.get("audio")
        elif event_name == "step.delta":
            # gemini interactions stream; other step deltas carry no audio
            delta = obj.get("delta")
            if isinstance(delta, dict) and delta.get("type") == "audio":
                audio = delta.get("data")
        elif event_name == "error":
            raise RuntimeError(f"tts stream error: {payload}")
        if isinstance(audio, str):
            chunk = base64.b64decode(audio)
            parts.append(chunk)
            if on_chunk is not None:
                on_chunk(chunk)
        elif event_name == "speech.audio.done":
            if isinstance(obj.get("usage"), dict):
                usage = obj["usage"]
            if isinstance(obj.get("timings"), dict):
                timings = obj["timings"]

    for raw in resp:
        if cancel is not None and cancel.is_set():
            break
        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        if line == "":
            dispatch()
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            current_event = line[6:].strip()
        elif line.startswith("data:"):
            data_buffer.append(line[5:].lstrip())
    if cancel is None or not cancel.is_set():
        dispatch()

    return b"".join(parts), usage, timings


def _post_sse(
    url: str,
    body: dict,
    on_chunk: Any | None = None,
    cancel: Any | None = None,
    api_key: str = "",
    headers: dict[str, str] | None = None,
) -> tuple[bytes, dict, dict]:
    """POST json body, parse the SSE reply, return (audio, usage, timings).

    an on_chunk callback receives each delta as it arrives, so playback can
    begin before synthesis finishes; that needs the server emitting raw pcm
    (response_format=pcm, stream_batch_size>0). a failure after any of the
    take has been handed over is final -- a retry would replay its opening.
    """
    req = _json_request(url, body, api_key, sse=True, headers=headers)
    delivered = False

    def relay(chunk: bytes) -> None:
        nonlocal delivered
        delivered = True
        if on_chunk is not None:
            on_chunk(chunk)

    def attempt() -> tuple[bytes, dict, dict]:
        with urllib.request.urlopen(req, timeout=TTS_HTTP_TIMEOUT) as resp:
            audio, usage, timings = _read_sse(
                resp, on_chunk=relay if on_chunk else None, cancel=cancel
            )
        cancelled = cancel is not None and cancel.is_set()
        if not audio and not cancelled:
            raise RuntimeError("tts sse response contained no audio")
        return audio, usage, timings

    return _request(attempt, lambda e: not delivered and _retryable(e))


def _post_stream(
    url: str,
    body: dict,
    on_chunk: Any | None = None,
    cancel: Any | None = None,
    api_key: str = "",
    headers: dict[str, str] | None = None,
) -> bytes:
    """POST json, call on_chunk(bytes) as the audio body arrives, return it all.

    hosted providers answer /audio/speech with a chunked byte stream rather
    than SSE, so progressive playback means reading the socket incrementally.
    read1 hands back whatever has landed instead of waiting for a full buffer.

    if `cancel` is a threading.Event and it becomes set, stops reading early
    (partial audio is still returned). as with _post_sse, audio already handed
    to on_chunk rules out another attempt.
    """
    req = _json_request(url, body, api_key, headers=headers)
    delivered = False

    def attempt() -> bytes:
        nonlocal delivered
        parts: list[bytes] = []
        with urllib.request.urlopen(req, timeout=TTS_HTTP_TIMEOUT) as resp:
            read = getattr(resp, "read1", resp.read)
            while cancel is None or not cancel.is_set():
                chunk = read(STREAM_READ_BYTES)
                if not chunk:
                    break
                parts.append(chunk)
                if on_chunk is not None:
                    delivered = True
                    on_chunk(chunk)
        if not parts and (cancel is None or not cancel.is_set()):
            raise RuntimeError("tts response contained no audio")
        return b"".join(parts)

    return _request(attempt, lambda e: not delivered and _retryable(e))


def _post_json(
    url: str,
    body: dict,
    api_key: str = "",
    headers: dict[str, str] | None = None,
    retryable: Callable[[Exception], bool] = _retryable,
) -> bytes:
    """send json post request, return response bytes."""
    req = _json_request(url, body, api_key, headers=headers)

    def attempt() -> bytes:
        with urllib.request.urlopen(req, timeout=TTS_HTTP_TIMEOUT) as resp:
            response_bytes: bytes = resp.read()
            return response_bytes

    return _request(attempt, retryable)


def _refused(err: Exception) -> bool:
    """retryable only when the server answered without acting on the request.

    for a post that creates something: a socket dropped after sending may
    have created it already, and a second send would make a duplicate.
    """
    return isinstance(err, urllib.error.HTTPError) and err.code in TTS_RETRY_STATUS


def _delete(url: str, headers: dict[str, str] | None = None) -> None:
    """send a DELETE, discarding the reply body."""
    req = urllib.request.Request(url, headers=headers or {}, method="DELETE")

    def attempt() -> None:
        with urllib.request.urlopen(req, timeout=TTS_HTTP_TIMEOUT) as resp:
            resp.read()

    _request(attempt)


def _http_status(err: Exception) -> int | None:
    """status code behind a failure _request surfaced, if it was an http one."""
    cause = err.__cause__
    return cause.code if isinstance(cause, urllib.error.HTTPError) else None


def _post_multipart(
    url: str,
    fields: dict[str, str],
    files: dict[str, tuple[str, bytes]],
    api_key: str = "",
) -> dict:
    """send multipart form post, return parsed json response."""
    boundary = "----autiobook-boundary-7d4a6d158c9b"
    body_parts = []

    for name, value in fields.items():
        body_parts.append(f"--{boundary}\r\n".encode())
        body_parts.append(
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode()
        )
        body_parts.append(value.encode() + b"\r\n")

    for name, (filename, data) in files.items():
        body_parts.append(f"--{boundary}\r\n".encode())
        body_parts.append(
            f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'.encode()
        )
        body_parts.append(b"Content-Type: application/octet-stream\r\n\r\n")
        body_parts.append(data + b"\r\n")

    body_parts.append(f"--{boundary}--\r\n".encode())
    body = b"".join(body_parts)

    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            **_auth_headers(api_key),
        },
    )

    def attempt() -> dict:
        with urllib.request.urlopen(req, timeout=TTS_HTTP_TIMEOUT) as resp:
            parsed: dict = json.loads(resp.read())
            return parsed

    return _request(attempt)


def _pcm_bytes_to_numpy(pcm_data: bytes) -> np.ndarray:
    """decode signed 16-bit little-endian pcm to float32 samples."""
    return np.frombuffer(pcm_data, dtype=PCM_DTYPE).astype(np.float32) / PCM_FULL_SCALE


def _wav_bytes_to_numpy(wav_data: bytes) -> tuple[np.ndarray, int]:
    """decode container bytes (wav, mp3) to numpy array and sample rate."""
    audio, sr = sf.read(io.BytesIO(wav_data), dtype="float32")
    return audio, sr


def _decode_audio(data: bytes, response_format: str) -> np.ndarray:
    """decode a speech response body into float32 samples.

    raw pcm carries no header, so its rate is assumed to be SAMPLE_RATE --
    what openrouter, openai and the local server all emit.
    """
    if response_format == TTS_FORMAT_PCM:
        return _pcm_bytes_to_numpy(data)
    audio, _ = _wav_bytes_to_numpy(data)
    return audio


def _numpy_to_wav_bytes(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """encode numpy array to wav bytes."""
    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="WAV")
    return buf.getvalue()


class HTTPTTSEngine:
    """tts engine that calls an openai-compatible or gemini speech api."""

    def __init__(self, config: HTTPTTSConfig | None = None):
        self.config = config or HTTPTTSConfig()

    @property
    def dialect(self) -> str:
        """request subset this backend understands (see config.TTS_DIALECTS)."""
        return resolve_dialect(self.config.dialect, self.config.api_base)

    @property
    def response_format(self) -> str:
        return resolve_response_format(self.config.response_format, self.dialect)

    @property
    def seeded(self) -> bool:
        """whether the backend varies output with the seed field.

        hosted providers document no seed for speech, so retries there
        explore fresh samples but cannot be reproduced.
        """
        return self.dialect == TTS_DIALECT_QWEN

    @property
    def streaming(self) -> bool:
        """whether takes can play while they render.

        the qwen server streams only when asked for a batch size; a hosted
        provider streams any request that asks, so it always can.
        """
        if self.dialect != TTS_DIALECT_QWEN:
            return True
        return self.config.stream_batch_size > 0

    def _speech_url(self) -> str:
        if self.dialect == TTS_DIALECT_GEMINI:
            return f"{self.config.api_base}/interactions"
        return f"{self.config.api_base}/audio/speech"

    def _auth(self) -> dict[str, Any]:
        """auth kwargs for the request helpers: a bearer token, or google's
        key header, which takes no bearer prefix."""
        if self.dialect == TTS_DIALECT_GEMINI:
            return {"headers": {"x-goog-api-key": self.config.api_key}}
        return {"api_key": self.config.api_key}

    def _voices_url(self) -> str:
        return f"{self.config.api_base}/audio/voices"

    def _require_qwen(self, feature: str) -> None:
        """reject a qwen-server-only feature on a hosted backend.

        hosted cloning exists but is a different mechanism (openrouter's
        stateless input_references, gemini's /voices resource) that this
        engine does not speak yet, so preset voices are the supported route.
        """
        if self.dialect != TTS_DIALECT_QWEN:
            raise RuntimeError(
                f"{feature} needs the qwen tts server; {self.config.api_base} "
                "serves preset voices only (run audition with --preset-voices)"
            )

    def list_voices(self) -> list[str]:
        """available preset voices for the configured model.

        hosted providers publish no discovery endpoint, so their voices come
        from configuration or the built-in table.
        """
        configured = self.config.voices or known_voices(self.config.model)
        if configured:
            return list(configured)
        if self.dialect == TTS_DIALECT_DEEPINFRA:
            resp = _get_json(
                f"{DEEPINFRA_VOICES_BASE}/voices", api_key=self.config.api_key
            )
            voices = resp.get("voices", []) if isinstance(resp, dict) else resp
            if isinstance(voices, list):
                out: list[str] = []
                for item in voices:
                    if isinstance(item, dict):
                        vid = item.get("voice_id") or item.get("id")
                        if vid:
                            out.append(str(vid))
                    elif item:
                        out.append(str(item))
                if out:
                    return out
            return []
        if self.dialect != TTS_DIALECT_QWEN:
            raise RuntimeError(
                f"{self.config.api_base} has no /audio/voices endpoint and no "
                f"voices are known for '{self.config.model}'; pass --tts-voices "
                "(or set AUTIOBOOK_TTS_VOICES) with the names it accepts"
            )
        url = self._voices_url()
        if self.config.model:
            url = f"{url}?model={self.config.model}"
        resp = _get_json(url, api_key=self.config.api_key)
        # response shape: {model_name: [voice, ...]} or {"voices": [...]}
        if isinstance(resp, dict):
            for v in resp.values():
                if isinstance(v, list):
                    return [str(x) for x in v]
        return []

    def _speech_body(
        self, text: str, voice: str = "", instruct: str = ""
    ) -> dict[str, Any]:
        """build the /audio/speech body accepted by the configured dialect.

        the qwen sampler and language fields are omitted for hosted providers:
        they are silently dropped at best and rejected at worst, and a rejected
        request is still a billable round trip.
        """
        if self.dialect == TTS_DIALECT_GEMINI:
            return self._gemini_body(text, voice, instruct)
        if self.dialect == TTS_DIALECT_DEEPINFRA:
            # chatterbox-turbo on deepinfra reads input verbatim and takes no
            # qwen sampler extensions; direction is not prefixed into text.
            return {
                "model": self.config.model,
                "input": text,
                "voice": voice or self.config.speaker,
                "response_format": self.response_format,
            }
        if instruct and self.config.direction == TTS_DIRECTION_PREFIX:
            text = TTS_DIRECTION_TEMPLATE.format(instruct=instruct, text=text)
            instruct = ""

        body: dict[str, Any] = {
            "model": self.config.model,
            "input": text,
            "voice": voice or self.config.speaker,
            "response_format": self.response_format,
        }
        if instruct:
            body["instructions"] = instruct
        if self.dialect == TTS_DIALECT_OPENAI:
            return body

        body["language"] = self.config.language
        if self.config.temperature is not None:
            body["temperature"] = self.config.temperature
        if self.config.top_k is not None:
            body["top_k"] = self.config.top_k
        if self.config.repetition_penalty is not None:
            body["repetition_penalty"] = self.config.repetition_penalty
        if self.config.seed > 0:
            body["seed"] = self.config.seed
        return body

    def _gemini_body(
        self,
        text: str,
        voice: str = "",
        instruct: str = "",
        response_format: str = "",
    ) -> dict[str, Any]:
        """build an interactions api body for a single-speaker take.

        gemini 3.8 reads `text` as a verbatim transcript, so direction always
        travels as speech_metadata.style, whatever --tts-direction says: a
        prefixed direction would be spoken. store=false keeps each take from
        being retained server-side as conversation state nobody resumes.
        """
        response_format = response_format or self.response_format
        mime_type = GEMINI_MIME_TYPES.get(response_format)
        if mime_type is None:
            raise RuntimeError(
                f"gemini tts cannot serve response format "
                f"'{response_format}'; use one of "
                f"{', '.join(GEMINI_MIME_TYPES)}"
            )
        content: dict[str, Any] = {"type": "text", "text": text}
        if instruct:
            content["annotations"] = [{"type": "speech_metadata", "style": instruct}]
        return {
            "model": self.config.model,
            "input": [{"type": "user_input", "content": [content]}],
            "response_format": {
                "type": "audio",
                "mime_type": mime_type,
                "sample_rate": SAMPLE_RATE,
            },
            "generation_config": {
                "speech_config": [{"voice": voice or self.config.speaker}]
            },
            "store": False,
        }

    @property
    def supports_multi_speaker(self) -> bool:
        """true when the backend can render multiple speakers in one request."""
        return self.dialect == TTS_DIALECT_GEMINI

    def _gemini_multispeaker_body(
        self,
        turns: list[dict[str, str]],
        response_format: str = "",
    ) -> dict[str, Any]:
        """build an interactions api body for a multi-speaker batch of turns.

        each turn carries `speaker`, `voice`, `text`, and optional `style`.
        """
        response_format = response_format or self.response_format
        mime_type = GEMINI_MIME_TYPES.get(response_format)
        if mime_type is None:
            raise RuntimeError(
                f"gemini tts cannot serve response format "
                f"'{response_format}'; use one of "
                f"{', '.join(GEMINI_MIME_TYPES)}"
            )
        speech_config: list[dict[str, str]] = []
        seen_speakers: set[str] = set()
        for turn in turns:
            speaker = turn["speaker"]
            if speaker not in seen_speakers:
                seen_speakers.add(speaker)
                speech_config.append({"speaker": speaker, "voice": turn["voice"]})

        # gemini's multi-speaker mode requires 2..10 distinct speakers. when a
        # batch contains only one speaker (e.g. an unbroken narration passage),
        # emit the single-speaker speech_config shape (no `speaker` keys).
        single_speaker = len(speech_config) == 1
        if single_speaker:
            speech_config = [{"voice": speech_config[0]["voice"]}]

        content: list[dict[str, Any]] = []
        for turn in turns:
            block: dict[str, Any] = {"type": "text", "text": turn["text"]}
            meta: dict[str, str] = {"type": "speech_metadata"}
            if not single_speaker:
                meta["speaker"] = turn["speaker"]
            if turn.get("style"):
                meta["style"] = turn["style"]
            if len(meta) > 1:
                block["annotations"] = [meta]
            content.append(block)
        return {
            "model": self.config.model,
            "input": [{"type": "user_input", "content": content}],
            "response_format": {
                "type": "audio",
                "mime_type": mime_type,
                "sample_rate": SAMPLE_RATE,
            },
            "generation_config": {"speech_config": speech_config},
            "store": False,
        }

    def synthesize_multispeaker(
        self, turns: list[dict[str, str]]
    ) -> tuple[np.ndarray, int]:
        """synthesize a chronological sequence of speaker-tagged turns in one call."""
        self._require_gemini("multi-speaker synthesis")
        if not turns:
            return np.zeros(0, dtype=np.float32), SAMPLE_RATE
        body = self._gemini_multispeaker_body(turns)
        reply = json.loads(_post_json(self._speech_url(), body, **self._auth()))
        return _decode_audio(_gemini_audio(reply), self.response_format), SAMPLE_RATE

    def _synthesize_one(
        self, text: str, voice: str = "", instruct: str = ""
    ) -> np.ndarray:
        """synthesize a single text string to audio."""
        body = self._speech_body(text, voice, instruct)
        url = self._speech_url()
        key = self.config.api_key

        if self.dialect == TTS_DIALECT_GEMINI:
            reply = json.loads(_post_json(url, body, **self._auth()))
            return _decode_audio(_gemini_audio(reply), self.response_format)

        # the qwen server is asked over SSE first so llama-swap can record
        # usage/timings. hosted providers answer with raw bytes, so probing
        # them just buys a second billed synthesis of the same text.
        if self.dialect == TTS_DIALECT_QWEN:
            try:
                data, _usage, _timings = _post_sse(
                    url, {**body, "stream_format": "sse"}, api_key=key
                )
            except (RuntimeError, *TRANSPORT_ERRORS):
                # a server whose sse endpoint is broken or gone may still
                # answer the plain post, and it costs one more local request
                data = _post_json(url, body, api_key=key)
        else:
            data = _post_json(url, body, api_key=key)
        return _decode_audio(data, self.response_format)

    def synthesize(
        self, text: str | list[str], instruct: str = "", speaker: str | None = None
    ) -> tuple[np.ndarray | list[np.ndarray], int]:
        """synthesize speech from text."""
        voice = speaker or self.config.speaker
        if isinstance(text, str):
            return self._synthesize_one(text, voice, instruct), SAMPLE_RATE

        results = [self._synthesize_one(t, voice, instruct) for t in text]
        return results, SAMPLE_RATE

    def design_voice(self, text: str, instruct: str) -> tuple[np.ndarray, int]:
        """generate speech with voice design instruction."""
        if self.dialect == TTS_DIALECT_GEMINI:
            # style shapes delivery, not identity: gemini builds a voice from
            # a description only through its /voices resource
            self._require_qwen("voice design")
        return self._synthesize_one(text, instruct=instruct), SAMPLE_RATE

    def design_voice_stream(
        self,
        text: str,
        instruct: str,
        on_chunk: Any | None = None,
        cancel: Any | None = None,
        voice: str = "",
    ) -> tuple[np.ndarray, int]:
        """streaming variant of design_voice: calls on_chunk(pcm_bytes) as audio
        arrives, so playback can begin before synthesis finishes.

        pcm is forced regardless of the configured response format: the player
        is fed raw samples, and a container would arrive header-first.
        """
        url = self._speech_url()
        key = self.config.api_key

        if self.dialect == TTS_DIALECT_GEMINI:
            # gemini streams json events rather than a bare body; alt=sse asks
            # for them framed as server-sent events
            body = {
                **self._gemini_body(text, voice, instruct, TTS_FORMAT_PCM),
                "stream": True,
            }
            pcm_bytes, _usage, _timings = _post_sse(
                f"{url}?alt=sse",
                body,
                on_chunk=on_chunk,
                cancel=cancel,
                **self._auth(),
            )
            return _pcm_bytes_to_numpy(pcm_bytes), SAMPLE_RATE

        body = {
            **self._speech_body(text, voice, instruct),
            "response_format": TTS_FORMAT_PCM,
        }

        # the qwen server emits pcm inside sse deltas and needs a batch size;
        # hosted providers just stream the response body.
        if self.dialect == TTS_DIALECT_QWEN:
            batch_size = max(
                1, int(self.config.stream_batch_size or STREAM_BATCH_FALLBACK)
            )
            body["stream_format"] = "sse"
            body["stream_batch_size"] = batch_size
            pcm_bytes, _usage, _timings = _post_sse(
                url, body, on_chunk=on_chunk, cancel=cancel, api_key=key
            )
        else:
            pcm_bytes = _post_stream(
                url, body, on_chunk=on_chunk, cancel=cancel, api_key=key
            )
        return _pcm_bytes_to_numpy(pcm_bytes), SAMPLE_RATE

    def _get_or_create_voice(
        self, ref_audio: np.ndarray | tuple | str, ref_text: str, refresh: bool = False
    ) -> str:
        """create a server-side voice from reference audio, with caching.

        refresh=True re-registers even on a cache hit, for when the server has
        forgotten the id we hold."""
        if self.dialect not in (TTS_DIALECT_QWEN, TTS_DIALECT_DEEPINFRA):
            self._require_qwen("voice cloning")
        # normalize ref_audio to (audio_array, sample_rate)
        if isinstance(ref_audio, (str, Path)):
            audio_path = str(ref_audio)
            audio_data, audio_sr = sf.read(audio_path, dtype="float32")
        elif isinstance(ref_audio, tuple):
            audio_data, audio_sr = ref_audio
            audio_path = f"<array:{id(audio_data)}>"
        else:
            audio_data = ref_audio
            audio_sr = SAMPLE_RATE
            audio_path = f"<array:{id(audio_data)}>"

        cache_key = (self.config.api_base, audio_path, ref_text)
        if not refresh and cache_key in _voice_cache:
            return _voice_cache[cache_key]

        wav_bytes = _numpy_to_wav_bytes(audio_data, audio_sr)

        if self.dialect == TTS_DIALECT_DEEPINFRA:
            # chatterbox-turbo requires >= ~5s of reference audio (shorter clips
            # trigger HTTP 500 inference error) and works best with 6-15s clips.
            min_samples = int(audio_sr * 6)
            max_samples = int(audio_sr * 15)
            clip = audio_data
            if len(clip) < min_samples and len(clip) > 0:
                gap = np.zeros(int(audio_sr * 0.25), dtype=clip.dtype)
                parts = [clip]
                total = len(clip)
                while total < min_samples:
                    parts.extend([gap, clip])
                    total += len(gap) + len(clip)
                clip = np.concatenate(parts)
            if len(clip) > max_samples:
                clip = clip[:max_samples]
            wav_bytes = _numpy_to_wav_bytes(clip, audio_sr)

            stem = (
                Path(audio_path).stem
                if not audio_path.startswith("<")
                else "autiobook_clone"
            )
            import hashlib

            clip_tag = hashlib.sha256(wav_bytes).hexdigest()[:8]
            name = f"{stem}_{clip_tag}"

            # reuse an already-uploaded voice with the same content-tagged name
            # so resumed runs do not create duplicate voices on deepinfra.
            try:
                existing = _get_json(
                    f"{DEEPINFRA_VOICES_BASE}/voices", api_key=self.config.api_key
                )
                for item in (
                    existing.get("voices", []) if isinstance(existing, dict) else []
                ):
                    if isinstance(item, dict) and item.get("name") == name:
                        vid = item.get("voice_id") or item.get("id")
                        if vid:
                            _voice_cache[cache_key] = str(vid)
                            print(f"reusing deepinfra voice: {vid} ({name})")
                            return str(vid)
            except Exception:
                pass

            try:
                resp = _post_multipart(
                    f"{DEEPINFRA_VOICES_BASE}/voices/add",
                    fields={"name": name, "description": "autiobook voice"},
                    files={"files": ("reference.wav", wav_bytes)},
                    api_key=self.config.api_key,
                )
            except RuntimeError as e:
                if "voice" in str(e).lower() and "403" in str(e):
                    raise RuntimeError(
                        f"{e} — enable the 'voice' scope on your DEEPINFRA_API_KEY "
                        "to upload custom reference voices"
                    ) from e
                raise
            voice_id = str(resp.get("voice_id") or resp["id"])
            _voice_cache[cache_key] = voice_id
            print(f"created deepinfra voice: {voice_id} ({name})")
            return voice_id

        fields = {"name": "autiobook_clone", "ref_text": ref_text}
        if self.config.model:
            fields["model"] = self.config.model

        resp = _post_multipart(
            self._voices_url(),
            fields=fields,
            files={"audio_sample": ("reference.wav", wav_bytes)},
            api_key=self.config.api_key,
        )

        voice_id = str(resp["id"])
        _voice_cache[cache_key] = voice_id
        print(f"created server voice: {voice_id} ({resp.get('mode', 'xvec')})")
        return voice_id

    def _require_gemini(self, feature: str) -> None:
        """reject a gemini-only feature on any other backend."""
        if self.dialect != TTS_DIALECT_GEMINI:
            raise RuntimeError(
                f"{feature} needs gemini tts (--tts-dialect gemini); "
                f"{self.config.api_base} does not offer it"
            )

    def _gemini_voices_url(self, voice_id: str = "") -> str:
        url = f"{self.config.api_base}/voices"
        return f"{url}/{voice_id}" if voice_id else url

    def create_designed_voice(
        self,
        prompt: str,
        display_name: str,
        gender: str = "",
        language_code: str = "",
    ) -> tuple[str, bytes | None]:
        """design a stored gemini voice from a description.

        returns (voice_id, sample wav bytes or None). the voice persists in the
        google project, counts against its quota, and expires a year after its
        last use. a create is not retried once sent: a dropped reply may still
        have made the voice, and a second send would spend quota on a twin.
        """
        self._require_gemini("voice design")
        voice: dict[str, Any] = {
            "model": self.config.model,
            "type": "prompted",
            "display_name": display_name,
            "prompted": {"input": prompt},
        }
        if gender:
            voice["gender"] = gender
        if language_code:
            voice["language_code"] = language_code
        reply = json.loads(
            _post_json(
                self._gemini_voices_url(),
                {"store": True, "voice": voice},
                retryable=_refused,
                **self._auth(),
            )
        )
        # the sdk exposes `id`; a resource name ("voices/voice_...") is the
        # other shape google apis answer with
        voice_id = reply.get("id") or str(reply.get("name", "")).rsplit("/", 1)[-1]
        if not voice_id:
            raise RuntimeError(f"gemini voice design returned no voice id: {reply}")
        sample = (reply.get("sample_audio") or {}).get("data")
        return voice_id, base64.b64decode(sample) if sample else None

    def voice_exists(self, voice_id: str) -> bool:
        """whether google still holds a stored voice (it expires when unused)."""
        self._require_gemini("stored voices")
        try:
            _get_json(self._gemini_voices_url(voice_id), **self._auth())
        except RuntimeError as e:
            if _http_status(e) == 404:
                return False
            raise
        return True

    def delete_voice(self, voice_id: str) -> None:
        """delete a stored voice, freeing its quota slot; gone already is fine."""
        self._require_gemini("stored voices")
        try:
            _delete(self._gemini_voices_url(voice_id), **self._auth())
        except RuntimeError as e:
            if _http_status(e) != 404:
                raise

    def count_stored_voices(self) -> int:
        """custom voices (designed or replicated) the project holds."""
        self._require_gemini("stored voices")
        count = 0
        token = ""
        while True:
            query = [
                ("type", "prompted"),
                ("type", "replicated"),
                ("page_size", "1000"),
            ]
            if token:
                query.append(("page_token", token))
            url = f"{self._gemini_voices_url()}?{urllib.parse.urlencode(query)}"
            reply = _get_json(url, **self._auth())
            # the type filter already drops prebuilt voices; checking each
            # entry as well keeps a server that ignores it from inflating this
            count += sum(
                1
                for v in reply.get("voices") or []
                if isinstance(v, dict)
                and (
                    v.get("type") in ("prompted", "replicated")
                    or str(v.get("id", "")).startswith("voice_")
                )
            )
            token = reply.get("next_page_token") or ""
            if not token:
                return count

    def clone_voice(
        self,
        text: str | list[str],
        ref_audio: np.ndarray | tuple | str,
        ref_text: str,
    ) -> tuple[np.ndarray | list[np.ndarray], int]:
        """clone voice from reference audio via server api.

        server voice ids live in the model process's memory, so a swap or
        restart invalidates every id we hold. re-register once and retry rather
        than failing every remaining batch of the run.
        """
        voice_id = self._get_or_create_voice(ref_audio, ref_text)
        texts = [text] if isinstance(text, str) else list(text)

        try:
            results = [self._synthesize_one(t, voice=voice_id) for t in texts]
        except RuntimeError as e:
            if not _is_unknown_voice(e, voice_id):
                raise
            print(f"server forgot voice {voice_id}; re-registering...")
            voice_id = self._get_or_create_voice(ref_audio, ref_text, refresh=True)
            results = [self._synthesize_one(t, voice=voice_id) for t in texts]

        if isinstance(text, str):
            return results[0], SAMPLE_RATE
        return results, SAMPLE_RATE
