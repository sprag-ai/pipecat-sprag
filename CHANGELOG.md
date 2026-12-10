# Changelog

## 0.2.1

### Changed

- `SpragTurnParams.eot_threshold` defaults to `None`, which leaves the threshold to the server's default, instead of `0.6`. To keep the earlier behavior, pass `eot_threshold=0.6`. With `eot_threshold` unset, an `eager_eot_threshold` above the server's default is refused by the server with a `SessionConfigRefusedError`, not by `SpragTurnParams`.

### Fixed

- `SpragSTTService` marks a transcript as finalized when it covers everything the caller has said, so a turn analyzer such as `SpragTurnAnalyzer` or Smart Turn ends the turn when that transcript arrives instead of waiting for the STT timeout. Transcripts are not finalized with `turn_detection={"type": "server_vad"}`.
- `SpragSTTService` no longer commits less than 100 ms of audio, which the server refuses with an error that drops the session. A turn ended by both a VAD and `SpragTurnDetector` under `commit_on_turn_end=True` was committed twice, the second time with almost no audio.
- `SpragTurnDetector` and `SpragTurnAnalyzer` read caller audio as one stream of bytes, so a chunk that ends in the middle of a sample no longer drops the session at input rates other than 16 kHz.
- `SpragTTSService` tries a session that fails to open again after 0.5, 1, 2 and 4 s before the sentence fails, set with `connect_retry_delays`. A Sprag gateway that is restarting refuses new sessions with close code 1013 for a few seconds, and the sentence that opened the session used to be lost. A session refused for its key, or one that is not configured within `connect_timeout`, is not retried.
- `SpragSTTService(turn_detection=None)` sends `{"type": "server_vad"}`. It used to leave turn detection out, which Sprag reads as off, so no turn was ever committed or completed.

## 0.2.0

### Added

- `SpragTurnDetector`: Sprag's turn model as a processor that proposes the user's turn boundaries, for `ExternalUserTurnStrategies`, reporting `TurnMetricsData` for each turn.
- `SpragTurnAnalyzer`: Sprag's turn model as a streaming turn analyzer.
- `SpragAgentTextObserver`: gives either one the played words of the agent's last reply as context.
- `SpragTurnParams`: the session's settings, `eot_threshold`, `eager_eot_threshold`, `min_silence_ms`, and `eot_timeout_ms`, held to the server's bounds. Other values raise a `ValidationError` at construction.
- Event handlers on the detector and analyzer, each receiving a typed model: `on_turn_started`, `on_turn_update`, `on_eager_end`, `on_turn_resumed`, `on_turn_ended`, and `on_session_closed`.
- `usage` on the detector and analyzer: the model invocations in the latest connection's `session.closed`, or `None` while that connection is open or when it closed without one.
- `SessionConfigRefusedError`, the error a server refusal of the session's params reports, and `SessionRejectedError`, the error a rejected connection reports when a retry cannot clear it, such as an invalid API key or an unknown model. Neither is retried; network failures are.
- `SpragSTTService(commit_on_turn_end=True)`: transcribes each turn when `SpragTurnDetector` ends it, so turn detection needs no VAD.
- `examples/turn_detection.py`: a voice agent whose turns are decided by Sprag's turn model.
- `examples/demo.py`: the voice agent behind a Sprag-branded browser client, with turns decided by Sprag's turn model.

### Changed

- Requires `pipecat-ai` 1.12 or later.

## 0.1.0

### Added

- `SpragSTTService`: streaming transcription with Rhythm.
- `SpragLLMService`: Symphony, with function calling and token usage metrics.
- `SpragTTSService`: streaming speech with Chorus.
- `examples/voice_agent.py`: a voice agent running entirely on Sprag.
