# jbang-catalog

[JBang](https://www.jbang.dev/) catalog for [Beestream](https://github.com/beestream-ai) projects.
Each alias fetches the project and [TornadoVM](https://github.com/beehive-lab/TornadoVM) from Maven
Central, so there is nothing to build and no TornadoVM SDK to install.

## Usage

```bash
# Install JBang (if not already installed)
curl -Ls https://sh.jbang.dev | bash -s - app setup

# Check that jitNN runs on your GPU: a small matmul, and the backend it ran on
jbang jitnn@beestream-ai

# Run one of jitNN's examples; arguments follow the name
jbang jitnn@beestream-ai MnistMlp
jbang jitnn@beestream-ai Gpt2TextGeneration "The meaning of life is" 80

# Or install it as a command
jbang app install jitnn@beestream-ai
jitnn examples
```

## Available Aliases

| Alias | Description |
|-------|-------------|
| `jitnn` | [jitNN](https://github.com/beestream-ai/jitNN): deep learning in plain Java on any GPU, powered by TornadoVM |

## jitnn

```
jitnn [--metal|--cuda|--hip|--opencl|--cpu|--reference] [command] [arguments...]
```

| Command | What it does |
|---------|--------------|
| `check` (default) | runs a small matmul and prints the backend it ran on |
| `devices` | lists TornadoVM's devices, as `<driver>:<device>` |
| `examples` | lists the examples |
| `<Example> [args]` | runs one of [jitNN's examples](https://github.com/beestream-ai/jitNN/tree/v0.3.0/jitnn-examples), such as `MnistMlp`, `NanoGptShakespeare` or `BertFillMask` |

- jitNN picks the backend: Metal on Apple silicon, CUDA where the CUDA driver and toolkit are
  installed, HIP where ROCm is, OpenCL otherwise, and its CPU backend when there is no GPU.
  `--metal`, `--cuda`, `--hip` or `--opencl` picks another; `--cpu` runs on jitNN's CPU backend (Java
  Vector API), `--reference` on its scalar Java backend.
- JVM flags go in JBang's `-R` option, before the alias:
  `jbang -R-Djitnn.device=0:1 jitnn@beestream-ai MnistMlp` runs on another device, and
  `-R-Djitnn.native=auto` uses cuBLAS, cuDNN or MLX where installed.
- Examples download their data into `~/.jitnn/examples` on first use.
- The examples are compiled from jitNN's `v0.3.0` tag, the release the alias runs by default.
  `djl.TrainMnistDjl` is not included; it needs DJL.
- Another jitNN release, 0.2.0 or later: `jbang -Djitnn.version=0.2.0 jitnn@beestream-ai`. JBang's `-D` goes before
  the alias. It works for releases with the same examples as the default one.

## Moving to a new jitNN release

The **Bump jitNN** workflow (Actions tab, *Run workflow*) takes a version such as `0.2.0`. It checks
that the release is on Maven Central and tagged in jitNN, regenerates `JitnnCli.java` from that tag
(the default version and the examples), runs the check and an example on the CPU with JBang, and
commits to `main`. *Dry run* does everything but the commit. The same update runs locally with
`scripts/bump_jitnn.py <version>`.

## Requirements

- JDK 22 or newer (JBang offers to download one if yours is older)
- Your GPU's driver; on NVIDIA, also the CUDA toolkit (TornadoVM compiles CUDA kernels with its NVRTC);
  on AMD with HIP, ROCm with hipRTC
- No GPU? jitNN runs on its CPU backend; `--cpu` picks it without the notice.

## Links

- [jitNN](https://github.com/beestream-ai/jitNN)
- [TornadoVM](https://github.com/beehive-lab/TornadoVM)
- [JBang](https://www.jbang.dev/)
