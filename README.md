# Softbody Studio · Preview 1

把一块软垫压在另一块软垫上，横向拖动，再抬起。摩擦系数降到零时，切向力会怎样变化？时间步减半时，峰值力会变多少？用浏览器跑一次实验就能看到结果。

**[试用反馈](CONTRIBUTING.md) · [Apache-2.0](LICENSE) · [Build from source](#build-from-source)**

## 三分钟试用

从本次预览的发布附件下载 `softbody-studio-preview-1-demo.zip`，解压后用桌面 Edge 或 Chrome 打开 `Softbody-Studio.html`。程序在本地运行，不需要服务器、账号或 Python。源码包单独提供。

1. 等待默认工况完成。点击力曲线或拖动时间轴，将鼠标放在上垫表面查看相邻四面体的等效应力。
2. 点“步长复核”。程序切换物理子步并重算，虚线为上次结果。比较两次法向峰值和整条曲线的均方根差。
3. 选择“对照工况 · 无摩擦”，点“开始求解”。切向力应接近零。也可以导入随附的 `small-pad.json`，观察接触面积变化后的响应。
4. 对结果有疑问时，点“反馈摘要”，审阅内容后粘贴到项目 Issues。请描述期望结果和实际差异，尤其欢迎能复现的反例。

## 这份预览能验证什么

默认网格含 108 和 600 个四面体，上垫有 16 个接触探针。上垫从 4 mm 间隙开始下降 10 mm，横移 60 mm 后抬起。稳定 Neo-Hookean 模型，杨氏模量分别为 120 和 60 kPa，泊松比 0.25，摩擦系数 0.35，零重力。XPBD 每子步迭代 8 次。

| 物理子步 | 参考法向峰值 | 横移段平均 X 向力 |
| --- | ---: | ---: |
| 0.50 ms | 24.35 N | 8.33 N |
| 0.25 ms | 24.68 N | 8.43 N |

这些值来自默认算例，供复现检查。两种步长之间的差异衡量时间离散敏感性。数据均为仿真合成，尚未用实物或 Abaqus 独立验证。

实验台支持平底四面体上垫，顶面由位移驱动，底部探针沿固定竖直方向投影。接收面必须保持单值，探针不得滑出下垫。没有侧壁碰撞、任意 CAD 导入或材料损伤。其他杆、布料示例通过原生接口运行。

## Build from source

The browser demo runs the Rust solver in a local WebAssembly worker. This snapshot includes CPU rod, cloth and solid simulation, the [C header](include/softbody_sim.h), the [Python binding](python/softbody_sim.py), the [contact kernel](src/solid/interface.rs) and the [browser adapter](src/studio.rs). The browser controls are in Chinese.

Use stable Rust with the platform linker, Python 3.10+ and NumPy. For the optional comparison use Node.js 22+. Run commands from the extracted source root. Install the Wasm target and NumPy once. A virtual environment is recommended.

```sh
rustup target add wasm32-unknown-unknown
python -m pip install numpy
cargo build --offline --locked --release --lib --target wasm32-unknown-unknown
```

Set the Python module path in the same terminal. Use `$env:PYTHONPATH = 'python;benchmarks'` in PowerShell or `export PYTHONPATH=python:benchmarks` in bash. Use the default Cargo target directory.

```sh
python -B benchmarks/build_studio.py --output studio
```

Open `studio/Softbody-Studio.html`. The default experiment starts automatically. Click **步长复核** to switch between 0.50 and 0.25 ms substeps. Dashed curves show the previous run. Choose **对照工况 · 无摩擦**, then **开始求解**, to check that shear vanishes with zero friction.

### Native examples and validation

```sh
cargo test --offline --locked --all-targets
cargo build --offline --locked --release
python -B python/train_example.py --body rod --worlds 8
python -B python/train_example.py --body cloth --worlds 8
python -B -m unittest test_softbody_sim test_sliding_pad
python -B benchmarks/sliding_pad.py --output sliding-pad
node benchmarks/test_studio.cjs studio sliding-pad/trace.csv
```

The comparison checks four runs across two friction settings and two substeps. It tests numerical agreement between two builds of the same solver. The fixed-normal contact demo is limited to flat-bottom pads over a single receiving surface. The synthetic outputs have no independent experimental or Abaqus validation.

CSV contains 801 samples at 2 ms intervals. Compression is positive, X shear acts on the lower pad and displacement includes the initial 4 mm clearance. JSON adds both meshes, solver digest and 161 snapshots at 10 ms intervals. Positions are in mm, cell von Mises stresses in kPa and probe forces in N. The full JSON includes imported geometry. Use **反馈摘要** for a smaller report that omits raw geometry and traces.
