# External vision weights

PBatch's [model card](https://huggingface.co/PBatch23888/clashroyale) gives MIT terms. The dashboard uses the hash-verified ONNX tile detector and optionally the card embedder with its embedding bank. The original vendored detector and HUD readers remain available. [MIT notice](../../clashroyalebuildabot/LICENSE.md) · [Pinned decoder source](https://github.com/Pbatch/ClashRoyaleBuildABot/blob/e8daa011b0bc991d1e0ff7f082fabd003bc24fff/clashroyalebuildabot/detectors/unit_detector.py)

Revision `803deed741b2fa91f6a77a9a336555a0eda8e13c`. The files are in `pbatch/` and ignored by Git.

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| [units_tiles.onnx](https://huggingface.co/PBatch23888/clashroyale/resolve/803deed741b2fa91f6a77a9a336555a0eda8e13c/units_tiles.onnx) | 16,288,517 | `65600908b448a72d94d470b234868105a3425059bbaddb365b7976d71f7d3c67` |
| [card_embedder.onnx](https://huggingface.co/PBatch23888/clashroyale/resolve/803deed741b2fa91f6a77a9a336555a0eda8e13c/card_embedder.onnx) | 1,235,672 | `54e92ad95c049ac807c8739e0d794aa370b4f34ec713188ee17e185c6b8bb9e4` |
| [card_embeddings.npz](https://huggingface.co/PBatch23888/clashroyale/resolve/803deed741b2fa91f6a77a9a336555a0eda8e13c/card_embeddings.npz) | 110,310 | `76e024955f247d96bc788cbe7541b898715b6e55d631e48f4f70d7b887088cfc` |
| [tower_hp_digits.onnx](https://huggingface.co/PBatch23888/clashroyale/resolve/803deed741b2fa91f6a77a9a336555a0eda8e13c/tower_hp_digits.onnx) | 865,258 | `74b5357ad631a8898f09a3fb011c4eabf84f099b13e2644d8f0a2c6f09cda760` |
| [timer_digits.onnx](https://huggingface.co/PBatch23888/clashroyale/resolve/803deed741b2fa91f6a77a9a336555a0eda8e13c/timer_digits.onnx) | 218,157 | `abef7808bbfe0b67b04a287f707b3a2e78e59f2983af2df9cc7c80b1c1cdcdaf` |
| [elixir_digits.onnx](https://huggingface.co/PBatch23888/clashroyale/resolve/803deed741b2fa91f6a77a9a336555a0eda8e13c/elixir_digits.onnx) | 209,701 | `39b8ef9a1f0bd1ba1e2c8b4410990928c4e9bfcd85773ee6df1cc746b45b8f92` |

Run these commands from the repository root. The three runtime files stay under the ignored model directory. The detector verifies the weights before passing them to ONNX Runtime. Its input is `[1,480,352,3]` RGB uint8.

```powershell
$modelDir = 'perception/models/external/pbatch'
$revision = '803deed741b2fa91f6a77a9a336555a0eda8e13c'
$modelBase = "https://huggingface.co/PBatch23888/clashroyale/resolve/$revision"
$hashes = @{
    'units_tiles.onnx' = '65600908b448a72d94d470b234868105a3425059bbaddb365b7976d71f7d3c67'
    'card_embedder.onnx' = '54e92ad95c049ac807c8739e0d794aa370b4f34ec713188ee17e185c6b8bb9e4'
    'card_embeddings.npz' = '76e024955f247d96bc788cbe7541b898715b6e55d631e48f4f70d7b887088cfc'
}
New-Item -ItemType Directory -Force $modelDir | Out-Null
foreach ($name in $hashes.Keys) {
    $destination = Join-Path $modelDir $name
    Invoke-WebRequest -Uri "$modelBase/$name" -OutFile $destination
    if ((Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash -ine $hashes[$name]) {
        throw "Checksum mismatch for $name"
    }
}
```

[SudhishNeel V8/V9](https://huggingface.co/SudhishNeel/clash-royale-detector/tree/5cebaf527242a6a848c79ba697d5568d3f403276) list license `other` and ship `.pt` files. These weights require clear permission and a safely loadable export before inclusion.
