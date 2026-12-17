///usr/bin/env jbang "$0" "$@" ; exit $?
//JAVA 22+
//DEPS ai.beestream:jitnn-bom:${jitnn.version:0.3.0}@pom
//DEPS ai.beestream:jitnn-core
//DEPS ai.beestream:jitnn-nn
//DEPS ai.beestream:jitnn-onnx
//DEPS io.github.beehive-lab:tornado-api
//DEPS io.github.beehive-lab:tornado-runtime
//DEPS io.github.beehive-lab:tornado-drivers-cuda
//DEPS io.github.beehive-lab:tornado-drivers-opencl
//DEPS io.github.beehive-lab:tornado-drivers-metal
//DEPS io.github.beehive-lab:tornado-cublas
//DEPS io.github.beehive-lab:tornado-cudnn
//DEPS io.github.beehive-lab:tornado-cufft
//DEPS io.github.beehive-lab:tornado-cusparse
//DEPS io.github.beehive-lab:tornado-cutlass
//DEPS io.github.beehive-lab:tornado-mlx
//DEPS io.github.beehive-lab:tornado-nccl
//SOURCES https://raw.githubusercontent.com/beestream-ai/jitNN/v${jitnn.version:0.3.0}/jitnn-examples/src/main/java/ai/beestream/jitnn/examples/BertFillMask.java
//SOURCES https://raw.githubusercontent.com/beestream-ai/jitNN/v${jitnn.version:0.3.0}/jitnn-examples/src/main/java/ai/beestream/jitnn/examples/CharLstmShakespeare.java
//SOURCES https://raw.githubusercontent.com/beestream-ai/jitNN/v${jitnn.version:0.3.0}/jitnn-examples/src/main/java/ai/beestream/jitnn/examples/Cifar10ResNet.java
//SOURCES https://raw.githubusercontent.com/beestream-ai/jitNN/v${jitnn.version:0.3.0}/jitnn-examples/src/main/java/ai/beestream/jitnn/examples/CustomOpSwish.java
//SOURCES https://raw.githubusercontent.com/beestream-ai/jitNN/v${jitnn.version:0.3.0}/jitnn-examples/src/main/java/ai/beestream/jitnn/examples/DataParallelCifar10.java
//SOURCES https://raw.githubusercontent.com/beestream-ai/jitNN/v${jitnn.version:0.3.0}/jitnn-examples/src/main/java/ai/beestream/jitnn/examples/DcganMnist.java
//SOURCES https://raw.githubusercontent.com/beestream-ai/jitNN/v${jitnn.version:0.3.0}/jitnn-examples/src/main/java/ai/beestream/jitnn/examples/Examples.java
//SOURCES https://raw.githubusercontent.com/beestream-ai/jitNN/v${jitnn.version:0.3.0}/jitnn-examples/src/main/java/ai/beestream/jitnn/examples/GcnCora.java
//SOURCES https://raw.githubusercontent.com/beestream-ai/jitNN/v${jitnn.version:0.3.0}/jitnn-examples/src/main/java/ai/beestream/jitnn/examples/Gpt2TextGeneration.java
//SOURCES https://raw.githubusercontent.com/beestream-ai/jitNN/v${jitnn.version:0.3.0}/jitnn-examples/src/main/java/ai/beestream/jitnn/examples/H2oProstate.java
//SOURCES https://raw.githubusercontent.com/beestream-ai/jitNN/v${jitnn.version:0.3.0}/jitnn-examples/src/main/java/ai/beestream/jitnn/examples/IrisClassifier.java
//SOURCES https://raw.githubusercontent.com/beestream-ai/jitNN/v${jitnn.version:0.3.0}/jitnn-examples/src/main/java/ai/beestream/jitnn/examples/KerasImdbSentiment.java
//SOURCES https://raw.githubusercontent.com/beestream-ai/jitNN/v${jitnn.version:0.3.0}/jitnn-examples/src/main/java/ai/beestream/jitnn/examples/KerasMovieLens.java
//SOURCES https://raw.githubusercontent.com/beestream-ai/jitNN/v${jitnn.version:0.3.0}/jitnn-examples/src/main/java/ai/beestream/jitnn/examples/LeNetMnist.java
//SOURCES https://raw.githubusercontent.com/beestream-ai/jitNN/v${jitnn.version:0.3.0}/jitnn-examples/src/main/java/ai/beestream/jitnn/examples/Main.java
//SOURCES https://raw.githubusercontent.com/beestream-ai/jitNN/v${jitnn.version:0.3.0}/jitnn-examples/src/main/java/ai/beestream/jitnn/examples/MnistCnn.java
//SOURCES https://raw.githubusercontent.com/beestream-ai/jitNN/v${jitnn.version:0.3.0}/jitnn-examples/src/main/java/ai/beestream/jitnn/examples/MnistMlp.java
//SOURCES https://raw.githubusercontent.com/beestream-ai/jitNN/v${jitnn.version:0.3.0}/jitnn-examples/src/main/java/ai/beestream/jitnn/examples/NanoGptShakespeare.java
//SOURCES https://raw.githubusercontent.com/beestream-ai/jitNN/v${jitnn.version:0.3.0}/jitnn-examples/src/main/java/ai/beestream/jitnn/examples/OnnxImageClassification.java
//SOURCES https://raw.githubusercontent.com/beestream-ai/jitNN/v${jitnn.version:0.3.0}/jitnn-examples/src/main/java/ai/beestream/jitnn/examples/SmileTsneMnist.java
//SOURCES https://raw.githubusercontent.com/beestream-ai/jitNN/v${jitnn.version:0.3.0}/jitnn-examples/src/main/java/ai/beestream/jitnn/examples/TribuoWineQuality.java
//SOURCES https://raw.githubusercontent.com/beestream-ai/jitNN/v${jitnn.version:0.3.0}/jitnn-examples/src/main/java/ai/beestream/jitnn/examples/VaeMnist.java
//SOURCES https://raw.githubusercontent.com/beestream-ai/jitNN/v${jitnn.version:0.3.0}/jitnn-examples/src/main/java/ai/beestream/jitnn/examples/Word2VecShakespeare.java
//FILES iris.data=https://raw.githubusercontent.com/beestream-ai/jitNN/v${jitnn.version:0.3.0}/jitnn-examples/src/main/resources/iris.data
/*
 * Copyright (c) 2026 Beestream Ltd.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// jitNN and TornadoVM come from Maven Central: jitnn-bom pins jitNN and the TornadoVM it was
// built against (8.3.0). TornadoVM's CUDA, OpenCL and Metal drivers reach each vendor's driver
// through the foreign-function API, so no TornadoVM SDK is needed. A driver whose vendor library is
// absent finds no devices. Every TornadoVM library module is listed: jitNN refers to all of them.
// The examples are jitNN's own, compiled from the tag of the same version so they match the jars above.
// -Djitnn.version picks another release; scripts/bump_jitnn.py moves the default.
//JAVA_OPTIONS --enable-native-access=ALL-UNNAMED
//JAVA_OPTIONS --add-modules jdk.incubator.vector

import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;

import java.lang.foreign.Arena;
import java.lang.foreign.SymbolLookup;
import java.lang.reflect.InvocationTargetException;
import java.nio.file.DirectoryStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * JBang entry point for jitNN.
 *
 * <pre>
 *   jbang jitnn@beestream-ai                       # checks the backend with a small matmul
 *   jbang jitnn@beestream-ai devices               # lists TornadoVM's devices
 *   jbang jitnn@beestream-ai examples              # lists the examples
 *   jbang jitnn@beestream-ai MnistMlp              # runs one; arguments follow the name
 *   jbang jitnn@beestream-ai --opencl MnistMlp     # another backend
 * </pre>
 *
 * Needs JDK 22 or newer and a GPU driver (CUDA, OpenCL or Metal); no TornadoVM SDK.
 */
public class JitnnCli {

    /** jitNN's examples at the default version, by class name; generated by scripts/bump_jitnn.py. djl.TrainMnistDjl needs DJL and is not here. */
    static final List<String> EXAMPLES = List.of(
            "MnistMlp", "MnistCnn", "LeNetMnist", "IrisClassifier", "Cifar10ResNet", "CharLstmShakespeare",
            "NanoGptShakespeare", "VaeMnist", "DcganMnist", "Word2VecShakespeare", "GcnCora",
            "KerasImdbSentiment", "KerasMovieLens", "OnnxImageClassification", "BertFillMask",
            "Gpt2TextGeneration", "H2oProstate", "TribuoWineQuality", "SmileTsneMnist", "CustomOpSwish",
            "DataParallelCifar10", "Main");

    public static void main(String[] args) throws Throwable {
        List<String> rest = new ArrayList<>();
        String backend = null;
        for (String arg : args) {
            switch (arg) {
                case "--cuda", "--opencl", "--metal" -> backend = arg.substring(2);
                case "--cpu" -> System.setProperty("jitnn.backend", "cpu");
                case "--reference" -> System.setProperty("jitnn.backend", "reference");
                case "-h", "--help" -> {
                    usage();
                    return;
                }
                default -> rest.add(arg);
            }
        }
        rankBackend(backend != null ? backend : defaultBackend());

        String command = rest.isEmpty() ? "check" : rest.removeFirst();
        try {
            switch (command) {
                case "check" -> check();
                case "devices" -> uk.ac.manchester.tornado.drivers.TornadoDeviceQuery.main(new String[0]);
                case "examples" -> EXAMPLES.forEach(name -> System.out.println("  " + name));
                default -> runExample(command, rest.toArray(String[]::new));
            }
        } catch (Throwable t) {
            if (!noBackend(t)) {
                throw t;
            }
            System.err.println("TornadoVM found no device for its " + backendRankedFirst() + " backend: "
                    + t.getMessage().replaceAll("\\e\\[[0-9;]*m", ""));
            System.err.println("jitnn devices lists what TornadoVM sees; --cuda, --opencl or --metal picks another"
                    + " backend, --cpu runs on jitNN's CPU backend.");
            System.exit(3);
        }
    }

    /** Whether TornadoVM failed because the backend ranked first has no driver or device here. */
    private static boolean noBackend(Throwable t) {
        for (Throwable c = t; c != null; c = c.getCause()) {
            if (c.getClass().getSimpleName().equals("TornadoBackendNotFound")) {
                return true;
            }
        }
        return false;
    }

    private static String backendRankedFirst() {
        return List.of("cuda", "opencl", "metal").stream()
                .max((x, y) -> Integer.compare(Integer.getInteger("tornado." + x + ".priority", 0),
                        Integer.getInteger("tornado." + y + ".priority", 0)))
                .map(b -> b.equals("cuda") ? "CUDA" : b.equals("opencl") ? "OpenCL" : "Metal")
                .orElse("first");
    }

    private static void usage() {
        System.out.println("""
                usage: jitnn [--cuda|--opencl|--metal|--cpu|--reference] [command] [arguments...]

                commands:
                  check              runs a small matmul and prints the backend it ran on (default)
                  devices            lists TornadoVM's devices, as <driver>:<device>
                  examples           lists the examples
                  <Example> [args]   runs one of jitNN's examples, e.g. MnistMlp or Gpt2TextGeneration

                JVM flags go in JBang's -R option, e.g. jbang -R-Djitnn.device=0:1 jitnn@beestream-ai MnistMlp.
                Another jitNN release: jbang -Djitnn.version=<version> jitnn@beestream-ai.
                Examples download their data into ~/.jitnn/examples on first use.""");
    }

    /** The README's Hello: a 2x3 by 3x2 matmul, checked against the known answer. */
    private static void check() {
        Tensor a = Tensor.of(new float[] { 1, 2, 3, 4, 5, 6 }, 2, 3);
        Tensor b = Tensor.of(new float[] { 1, 0, 0, 1, 1, 1 }, 3, 2);
        float[] c = a.matmul(b).toFloatArray();
        boolean ok = Arrays.equals(c, new float[] { 4, 5, 10, 11 });
        System.out.println(JitnnRuntime.backend() + ": " + Arrays.toString(c) + (ok ? " ok" : " WRONG, expected [4.0, 5.0, 10.0, 11.0]"));
        if (!ok) {
            System.exit(1);
        }
    }

    private static void runExample(String name, String[] args) throws Throwable {
        if (!EXAMPLES.contains(name)) {
            System.err.println("no example or command named " + name + "; jitnn examples lists them, jitnn --help the commands");
            System.exit(2);
        }
        try {
            Class.forName("ai.beestream.jitnn.examples." + name)
                    .getMethod("main", String[].class)
                    .invoke(null, (Object) args);
        } catch (InvocationTargetException e) {
            throw e.getCause();
        }
    }

    /**
     * All three drivers are on the class path. TornadoVM runs on the backend ranked first and does
     * not fall back from it, so rank the chosen one first, then CUDA, OpenCL, Metal. A property set
     * on the command line wins.
     */
    private static void rankBackend(String backend) {
        List<String> order = new ArrayList<>(List.of("cuda", "opencl", "metal"));
        order.remove(backend);
        order.addFirst(backend);
        for (int i = 0; i < order.size(); i++) {
            String property = "tornado." + order.get(i) + ".priority";
            if (System.getProperty(property) == null) {
                System.setProperty(property, String.valueOf(order.size() - i));
            }
        }
    }

    /**
     * The backend to rank first when none is given, by the rule jitNN's run.sh and the jitllm
     * launcher use: Metal on Apple silicon; CUDA where the driver and NVRTC (from the CUDA toolkit,
     * which the CUDA backend compiles its kernels with) can both be found; OpenCL otherwise.
     */
    static String defaultBackend() {
        String os = System.getProperty("os.name", "").toLowerCase();
        if (os.contains("mac") && System.getProperty("os.arch", "").equals("aarch64")) {
            return "metal";
        }
        boolean windows = os.contains("win");
        boolean driver = loads(windows ? List.of("nvcuda.dll") : List.of("libcuda.so.1", "libcuda.so"));
        return driver && nvrtcPresent(windows) ? "cuda" : "opencl";
    }

    private static boolean nvrtcPresent(boolean windows) {
        if (!windows && loads(List.of("libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12"))) {
            return true;
        }
        List<Path> roots = new ArrayList<>();
        for (String variable : List.of("CUDA_PATH", "CUDA_HOME", "CUDA_ROOT")) {
            String value = System.getenv(variable);
            if (value != null && !value.isEmpty()) {
                roots.add(Path.of(value));
            }
        }
        roots.add(Path.of("/usr/local/cuda"));
        roots.addAll(children(Path.of("/usr/local"), "cuda-*"));
        String programFiles = System.getenv("ProgramFiles");
        if (programFiles != null && !programFiles.isEmpty()) {
            roots.addAll(children(Path.of(programFiles, "NVIDIA GPU Computing Toolkit", "CUDA"), "v*"));
        }
        for (Path root : roots) {
            for (String sub : List.of("lib64", "lib", "lib/x64", "bin", "bin/x64", "targets/x86_64-linux/lib",
                    "targets/sbsa-linux/lib")) {
                Path dir = root.resolve(sub);
                if (!children(dir, "libnvrtc.so*").isEmpty() || !children(dir, "nvrtc64_*.dll").isEmpty()) {
                    return true;
                }
            }
        }
        return false;
    }

    private static boolean loads(List<String> names) {
        for (String name : names) {
            try {
                SymbolLookup.libraryLookup(name, Arena.global());
                return true;
            } catch (IllegalArgumentException notFound) {
                // try the next name
            }
        }
        return false;
    }

    private static List<Path> children(Path dir, String glob) {
        List<Path> found = new ArrayList<>();
        if (Files.isDirectory(dir)) {
            try (DirectoryStream<Path> stream = Files.newDirectoryStream(dir, glob)) {
                stream.forEach(found::add);
            } catch (Exception ignored) {
                // unreadable: nothing found here
            }
        }
        return found;
    }
}
