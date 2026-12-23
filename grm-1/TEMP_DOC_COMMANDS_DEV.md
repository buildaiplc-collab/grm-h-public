# GRM-1 prototype - Windows x64

```
text -> Python encoder (worker.med) -> u32 codes -> ASM BRAIN (model.wmm) -> u32 codes -> Python decoder -> text
```

## Quick start

Only **Python 3** + **NumPy** are needed (`pip install numpy`). The brain is shipped pre-assembled
as `brain\grm1_brain.exe` (no C runtime, only `kernel32.dll`), and `worker.med` / `model.wmm` are already trained.

```bat
chat.bat                          :: interactive chat
chat.bat -p "what is a matrix"    :: one-shot
python grm1.py selftest           :: ASM brain vs. Python reference
python grm1.py inspect hi         :: NID, code, R1, R2, MR, control digit
setup.bat                         :: rebuild worker.med + retrain model.wmm from data\corpus.txt, then selftest
```

## Files

| File | Role |
|---|---|
| `brain\grm1_brain_win64.asm` | The brain, NASM / Win64 (kernel32 only). |
| `brain\grm1_brain.exe` | Pre-assembled brain. |
| `worker.med` | Matrix encoder-decoder (word <-> NID <-> 32-bit code, reference digit). |
| `model.wmm` | Weights matrix model (NID code table, W1/b1/W2/b2, context decays). |
| `grm1.py` | Tokenizer, encoder/decoder, training, file writers, ASM glue, tests. |
| `data\corpus.txt` | Training pairs (`prompt ||| reply`). Edit, then run `setup.bat`. |
| `brain\grm1_brain.asm` | Linux version of the same brain (not used on Windows). |

The brain CLI can also be used directly: `grm1_brain.exe model.wmm [max_tokens] < prompt.u32 > reply.u32`
(raw little-endian u32 codes in and out; exit codes 0 ok, 1 bad args/file, 2 bad model, 3 empty prompt).

## Rebuilding the brain (optional)

Needs [NASM](https://www.nasm.us/) on PATH plus either MinGW-w64 `gcc` or an MSVC x64 prompt (`link.exe`):

```bat
rebuild_brain.bat
```
which runs `nasm -f win64` and then
`gcc -nostdlib -nostartfiles -Wl,-e,start -Wl,--subsystem,console -o grm1_brain.exe grm1_brain_win64.asm.obj -lkernel32`
(or `link /subsystem:console /entry:start /nodefaultlib ... kernel32.lib`).

## What the brain does (per token)

1. 32-bit code -> two 16-bit blocks (`0x00441029` -> `0044 | 1029`)
2. each block -> 4 values = hex digit / 15
3. `MR = R1^T . R2` (4x4 FP32 outer product)
4. `ctxA = 0.5*ctxA + MR`, `ctxB = 0.85*ctxB + MR`
5. `[MR | ctxA | ctxB]` (48) -> `relu(W1x+b1)` -> `W2h+b2` -> argmax = next NID -> code
6. **Fourth-decimal rule:** control value = sum of the selected token's 16 MR entries (FP32);
   `d4 = round_half_even(ctrl * 10^4) mod 10`; equal to the reference digit -> continue, else stop.

## Testing status / limitations

- The Windows source was assembled and linked to a PE32+ exe, and the identical source was executed against
  a Win64-ABI kernel32 stub on Linux: 47/47 replies identical to the Python reference. The `.exe` itself
  has **not** been run on a real Windows machine - run `python grm1.py selftest` first; it should print 47/47 three times.
- The stop rule only means "sentence finished" because `worker.med` gives only `<eos>` a code that flips the digit.
- The outer product is rank-1; codes are chosen so every token still gets a distinct MR.
- 47 training pairs: a memoriser, not a language model. No speed claims; nothing is benchmarked.

## Vidéo explicative (MP4)

```bat
make_video.bat                    :: grm1_explainer.mp4 (1080p, 30 fps) ; compter quelques minutes
make_video.bat --preview          :: brouillon rapide 540p
make_video.bat --lang en --prompt "what is a matrix"
make_video.bat --speed 1.3        :: timeline plus courte
python make_video.py --still 30.5 image.png   :: une seule image
```
La vidéo utilise les vraies données de `worker.med` + `model.wmm` (codes, MR, contextes, activations, chiffres de contrôle).
Dépendances : `pip install pillow numpy imageio-ffmpeg` (installées par le .bat). Polices : Segoe UI / Consolas (repli automatique).
