# Architecture: MVP vs. the full PVAP design

The original Engineering Design Specification targets a production platform:
Kamailio + FreeSWITCH, Go/Python microservices over gRPC, vLLM/TensorRT-LLM,
Whisper-FA, VITS2, Kafka, Patroni, and a service mesh. This repository builds
the **smallest slice that carries a real call end to end**. Each component
sits behind an interface the full design can grow into.

| Full design | MVP here | Path to the full design |
| --- | --- | --- |
| Kamailio SBC + FreeSWITCH media | `gateway/` Go SIP UAS + RTP | Put Kamailio in front for auth, NAT and load-balancing. Or replace the gateway with FreeSWITCH + `mod_audio_stream` speaking the same framed protocol. |
| gRPC bidirectional streaming | framed TCP (`START/AUDIO/CLEAR/HANGUP`) | Same four messages map 1:1 onto a gRPC stream. Only `bridge/` changes. |
| Whisper-FA (fine-tuned) | `WhisperOnnxASR` (Whisper-turbo, onnxruntime) | Export the fine-tune with sherpa-onnx's `export-onnx.py` and pass the directory. |
| vLLM / TensorRT-LLM | `OpenAICompatLLM` (SSE) | No change; vLLM already serves this API. |
| VITS2 Persian TTS | `AvaTTS` → Ava Voice: Homo-GE2PE (NumPy) + Persian VITS (onnxruntime) | Fine-tune VITS2 on in-house voices and condition it on Ava's prosody plan. PVAP is unchanged. |
| Kafka, Patroni, Redis, MinIO | per-call JSON reports | Add when there is multi-tenant traffic to justify them. |
| Cilium + Linkerd | — | Out of scope until there are several services to mesh. |

## Call loop invariants

1. **The audio clock never waits on a model.** ASR, LLM and TTS run in worker
   threads. The outbound pump emits one 20 ms frame per tick.
2. **Speak while generating.** LLM output is cut into sentences, or long
   clauses at `،`, and each chunk goes to TTS as soon as it is complete.
   First-audio latency is therefore set by the first sentence, not the whole
   reply.
3. **Barge-in drops everything.** When the caller starts speaking during an
   agent turn, the reply task is cancelled, the LLM stream is told to stop,
   queued audio is cleared, and `CLEAR` flushes the gateway's playout. The
   interrupted turn is marked `interrupted` in the report.
4. **React like a person.** When the reply will be slow, a breath and a
   backchannel play within ~140 ms of the endpoint, and an inhale precedes
   the reply. Words added while the agent is thinking are merged into the
   same turn instead of being treated as an interruption.
5. **Every number in a report is measured on the wall clock** at the point the
   caller would notice it. "First audio" means the first frame actually handed
   to the gateway.

## Latency budget (target vs. measured)

| Segment | Design target | Measured here |
| --- | --- | --- |
| Endpointing (caller stops → turn ends) | 300–600 ms | 500 ms (`TurnTakingConfig.endpoint_ms`), ASR starts speculatively at 200 ms |
| First agent sound (breath/backchannel) | — | ≈ 140 ms after the endpoint |
| ASR | ≤ 150 ms | ~1.9 s alone, ~2.7 s under call load (Whisper-turbo, 2 CPU cores) ← bottleneck |
| LLM first token | ≤ 200 ms | not measured (rule-based) |
| TTS first chunk + pump | ≤ 150 ms | 100–400 ms (Ava neural voice, RTF ≈ 0.1) |
| Barge-in reaction | ≤ 200 ms | 100–120 ms |

## The interviewer (v1)

```
 candidate's browser ── WebSocket (16 kHz PCM + JSON) ──▶ InterviewHub (web/interview_routes.py)
                                                              │ one InterviewRun per interview
   CallSession  ◀── InterviewLLM ◀── InterviewEngine ◀── Plan (roles/*.toml)
   VAD → ASR        (what to say)     (state machine)
   (long answers in 12–24 s stretches)      │
        │                                    └─ language model: one validated reaction sentence only
        ▼
   stance-marked text ⟦praise⟧… → AvaTTS(stance=…) → audio + `agent` events → the orb
                                                  └─ at the end: Store → scoring → report (background)
```

* **Engine** (`pvap/interview/engine.py`): phases greeting → questions → candidate questions → done. Decides probe / elaborate /
  skip / repeat / clarify / next from key-point coverage; fixed phrases come from the plan so the questions are always the ones
  that were reviewed. `snapshot()/restore()` undo a decision the candidate never heard (they kept talking).
* **Stances** (`pvap/markup.py`, Ava `tts/stance.py`): the text stream carries `⟦stance⟧` markers; the session cuts text into
  sentence chunks and hands each chunk's stance to the voice. Unknown markers fall back to automatic stance.
* **Controller** (`pvap/interview/controller.py`): interview clock, silence prompts (9 s, then +11 s, then +12 s; two silent skips
  in a row end the interview), time limit, progress/caption events, saving and scoring.
* **Session additions**: `say()` (agent-initiated speech), `on_event` hooks, long-answer chunked ASR, `silence_since`.
* **Measured** (this sandbox, 2 shared CPU cores, real Whisper-turbo and Ava voice): a full 5-question interview with a simulated
  candidate ends `completed` and is scored; first agent audio 0.3 s after connect; ASR of a 12 s answer ≈ 6 s here (the agent says
  a short "آهان" meanwhile). Real hardware is faster. Re-run with `tools/interview_sim.py`; the page itself is checked in headless
  Chrome by `tools/browser_check.py` (fake microphone).
