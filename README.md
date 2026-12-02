# Sapiens2 Web

A static web page that runs Meta's Sapiens2 human-centric vision models on your photos, inside the browser.

**Open it:** https://pierre-mike.github.io/sapiens2-web/

You drop, paste or pick a photo of people, or take one with the camera. The page draws one of two results over it:

- **Pose:** 308 whole-body keypoints per person (body, feet, hands, face) joined by a skeleton.
- **Body parts:** a 29-class label map (hair, face and neck, upper and lower arms, hands, torso, clothing, shoes, lips, teeth and so on).

A toggle switches between the two, and **Download overlay** saves the photo with the result drawn on it as a PNG. Nothing is uploaded. The page is static, the photo stays in the tab, and the only network traffic is the one-time model download from Hugging Face.

## Models

| Task | Model | File used | Download |
|---|---|---|---|
| Pose | [facebook/sapiens2-pose-0.4b](https://huggingface.co/facebook/sapiens2-pose-0.4b) | `pose/pose_0.4b_fp32.onnx` from [WeReCooking/sapiens2-onnx](https://huggingface.co/WeReCooking/sapiens2-onnx) | 1.71 GB, fp32 |
| Body parts | [facebook/sapiens2-seg-0.4b](https://huggingface.co/facebook/sapiens2-seg-0.4b) | `seg/seg_0.4b_fp16.onnx` from the same repo | 817 MB, fp16 |
| Finding people | [hustvl/yolos-tiny](https://huggingface.co/hustvl/yolos-tiny) (Apache 2.0) | `onnx/model.onnx` from [Xenova/yolos-tiny](https://huggingface.co/Xenova/yolos-tiny) | 26 MB, fp32 |

The 0.4B models are the smallest Sapiens2 checkpoints and the only ones small enough for a browser. The community ONNX export ships pose only in fp32, because its author found that a plain fp16 cast breaks the pose and normal heads. Both file sets are pinned to a fixed commit, so the page keeps working if the repos change.

Pose is top-down, as in the upstream code. YOLOS-tiny finds each person, the page crops each box (padded by 1.25 and widened to a 3:4 aspect) to 768 x 1024, runs Sapiens2 once per person, and decodes the 192 x 256 heatmaps with the UDP codec and DARK sub-pixel refinement from the Sapiens2 repo. If no person is found, the whole photo is used as one box. **Flip averaging** also runs the mirrored crop and averages the two, as the upstream evaluation does, at twice the cost. Body parts run once on the whole photo resized to 768 x 1024, the same as the upstream test pipeline.

On an Apple silicon laptop with WebGPU, pose takes about 3 to 6 seconds per person, and body parts about 1.5 seconds per photo. Only one of the two Sapiens2 models stays in memory at a time. Files are saved in the browser's Cache Storage after the first download, so later visits read them from disk. **Delete downloaded models** removes them.

## License

Sapiens2 code and weights are released by Meta under the [Sapiens2 License](SAPIENS2-LICENSE.md) (a copy is in this repo, because `keypoints308.js` holds keypoint names, colors and skeleton links taken from the Sapiens2 repository). The license is not an open-source license. Its main terms:

- You may use, copy, modify and redistribute the materials, but must pass on a copy of the license with them and credit Sapiens2 in any publication that uses them.
- You may not use them for surveillance, for biometric processing, to identify or re-identify people, to make deepfakes or deceptive content, to infer health, demographic or other sensitive information without the required consent, or in pornographic or defamatory ways, among other listed uses.
- Use must comply with privacy and biometric data laws such as the GDPR and the CCPA, and with trade controls.
- The materials come as is, without warranty, and Meta may audit use or require deletion if it believes the terms are broken.

Use this page within those terms. The ONNX export repo states the same license as upstream. YOLOS-tiny is Apache 2.0 and onnxruntime-web is MIT.

## Browser support

- **Best:** Chrome or Edge 113 or later on a desktop or laptop with WebGPU. Body parts also need the GPU to support 16-bit floats (`shader-f16`), which Apple silicon and most recent GPUs do.
- **Without WebGPU** (for example Firefox on some systems, or older Safari), pose falls back to WebAssembly on the CPU, in a background worker so the page stays responsive. It works but takes several minutes per person, because GitHub Pages can't enable the cross-origin isolation that multithreaded WebAssembly needs. Body parts are turned off on this path, since that model is fp16. The page shows a notice in that case. Add `?backend=wasm` to the address to try the CPU path on a WebGPU machine.
- **Memory:** the pose model needs about 2 GB of GPU memory plus working space. Phones usually lack the memory and storage, so the layout works at phone width but the models are realistic only on computers.

The page uses [onnxruntime-web](https://www.npmjs.com/package/onnxruntime-web) 1.31.1, loaded from jsDelivr.

## Run locally

Serve the folder over `localhost` (WebGPU and Cache Storage need `https` or `localhost`):

```bash
python3 -m http.server 8000
```

Then open http://localhost:8000/. There is no build step. All paths are relative, so the same files work under `/sapiens2-web/` on GitHub Pages.

For scripted tests, the page exposes `window.sapiens2Web.run(fileOrBlob, { task: 'pose' | 'seg' })`, which loads the model if needed, runs it, draws the overlay and returns the keypoints or class pixel counts.

## Files

- `index.html`: page markup.
- `app.js`: model download and caching, preprocessing, inference, heatmap decoding and drawing.
- `style.css`: light and dark styles.
- `keypoints308.js`: names, colors, skeleton and left/right pairs for the 308 keypoints.
- `SAPIENS2-LICENSE.md`: the Sapiens2 License.
