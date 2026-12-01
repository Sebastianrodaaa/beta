# beta

Highlights where a climber should put the next hand and foot on a route, from first-person video (Ray-Ban Meta glasses), using **JEV** (OpenJev, the open System 1 decision model) as the policy.

```
frame ─► blue-hold segmentation ─► hold tracker (LK or online BootsTAPIR) ─┐
      └► MediaPipe hands ─► hand-on-hold contacts ─────────────────────────┤
                                                                           ▼
             overlay ◄── best hand move + best foot move ◄── JEV choice over "left hand -> H7", ...
```

- **Perception (every frame, ~25 ms on 8 CPU cores at 344 px):** HSV mask for the route colour, connected components as holds; a point per hold carried frame to frame so hold IDs survive head turns and hands covering them; MediaPipe Hand Landmarker for the arms, plus a contact test of finger landmarks against the hold masks.
- **Decision (JEV):** `beta/jev.py` compiles the scene into a short text state (hands, held/used/unused holds, positions) and one `choice` question whose options are moves (`right hand -> H7`, `left foot -> H3`, up to 52). OpenJev, through llama.cpp's `/v1/systemone`, returns a probability for every move with no generated tokens. The top hand move and top foot move are drawn. JEV is asked again when a contact changes, when a hand reaches its target, when a target leaves the view, and every 2 s.
- **Async:** the decision runs in a background thread, so the video loop never waits (`--mode async`, for live use). `--mode sync` pauses the video for each decision, which shows what the overlay looks like on hardware fast enough for JEV (offline render on a CPU box).
- **Baseline:** `--policy heuristic` is a reach-based scorer with the same option set, for runs without a JEV server.

## Run

```bash
pip install -e '.[dev]'            # add '.[tapir]' for the BootsTAPIR tracker
scripts/get_models.sh              # WITH_JEV=0 skips the 19 GB OpenJev weights
LLAMA_SERVER=/path/to/llama-server scripts/serve_jev.sh &   # llama.cpp with /v1/systemone (b12900+)
python -m beta climb1.mov -o out/beta.mp4 --mode sync      # or --mode async / --policy heuristic / --tracker tapir
pytest
```

Output: `out/beta.mp4` and `out/beta.json` (every decision, its latency and top-5 moves).

Options: `--image` also sends the frame to OpenJev (multimodal); `--show` opens a live window; `--refresh` sets the re-ask period.

## Speed

Measured on this 8-core CPU VM, no GPU:

| Part | Time |
| --- | --- |
| Perception + LK tracking, 344 px | 25 ms / frame alone, 31 ms next to llama-server (real time) |
| Online BootsTAPIR, 48 points, 256 px | ~0.4-0.6 s / frame alone; ~10 s / frame while llama-server shares the CPU |
| OpenJev Q4_K_M, one choice question (~325 prompt tokens) | ~33 s |
| Same, with the frame attached | ~45 s |
| Full climb1.mov render, `--mode sync` | 25 JEV decisions, median 26-36 s each, 13-18 min total |

OpenJev's model card gives ~80-210 ms per decision on an H100, so live use needs a GPU for JEV; perception already runs in real time on the CPU.

## Limits

- Holds are found by colour only. Blue shoes, tape and light-blue volumes can show up as holds; a learned segmenter (climbnet) would fix this.
- Feet are almost never in a first-person view, so foot targets are holds below the hands, not tracked feet.
- The route memory (`used`) only lasts while a hold keeps its track ID.
- OpenJev is CC-BY-NC-4.0: non-commercial use only.

## References

- [google-deepmind/tapnet](https://github.com/google-deepmind/tapnet): causal BootsTAPIR for online point tracking (`--tracker tapir`).
- [OpenJev / System 1 agents](https://arxiv.org/abs/2611.21053), [ggml-org/OpenJev-GGUF](https://huggingface.co/ggml-org/OpenJev-GGUF), llama.cpp `/v1/systemone`.
- [cydivision/climbnet](https://github.com/cydivision/climbnet): Mask R-CNN hold segmentation, the next step past colour masks.
- [3ab3abb/RoidBeta](https://github.com/3ab3abb/RoidBeta): real-time CV bouldering scorer; contact-on-hold idea.
- [cbrentas/holddetection](https://github.com/cbrentas/holddetection), [Ember404/CPP_HoldDetector](https://github.com/Ember404/CPP_HoldDetector): hold detection approaches.
- MediaPipe Hand Landmarker for hands.
