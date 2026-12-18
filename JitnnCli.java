///usr/bin/env jbang "$0" "$@" ; exit $?
//JAVA 22+
//DEPS ai.beestream:jitnn-bom:${jitnn.version:0.3.0}@pom
//DEPS ai.beestream:jitnn-core
//DEPS ai.beestream:jitnn-nn
//DEPS ai.beestream:jitnn-onnx
//DEPS io.github.beehive-lab:tornado-api
//DEPS io.github.beehive-lab:tornado-runtime
//DEPS io.github.beehive-lab:tornado-drivers-cuda
//DEPS io.github.beehive-lab:tornado-drivers-hip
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
// built against (8.3.0). TornadoVM's CUDA, HIP, OpenCL and Metal drivers reach each vendor's driver
// through the foreign-function API, so no TornadoVM SDK is needed. A driver whose vendor library is
// absent finds no devices. The HIP driver needs jitNN 0.2.0 or later, whose BOM lists it. Every
// TornadoVM library module is listed: jitNN refers to all of them.
// The examples are jitNN's own, compiled from the tag of the same version so they match the jars above.
// -Djitnn.version picks another release (0.2.0 or later); scripts/bump_jitnn.py moves the default.
//JAVA_OPTIONS --enable-native-access=ALL-UNNAMED
//JAVA_OPTIONS --add-modules jdk.incubator.vector

import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;

import java.lang.reflect.InvocationTargetException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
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
 * Needs JDK 22 or newer; no TornadoVM SDK. Runs on the GPU with its driver (CUDA, HIP, OpenCL or
 * Metal) installed, otherwise on jitNN's CPU backend.
 */
public class JitnnCli {

    /** TornadoVM's GPU backends, in the order jitNN prefers them. */
    static final List<String> BACKENDS = List.of("metal", "cuda", "hip", "opencl");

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
                case "--metal", "--cuda", "--hip", "--opencl" -> backend = arg.substring(2);
                case "--cpu" -> System.setProperty("jitnn.backend", "cpu");
                case "--reference" -> System.setProperty("jitnn.backend", "reference");
                case "-h", "--help" -> {
                    usage();
                    return;
                }
                default -> rest.add(arg);
            }
        }
        if (backend != null) {
            rankBackend(backend);
        }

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
            System.err.println("jitnn devices lists what TornadoVM sees; --metal, --cuda, --hip or --opencl picks another"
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
        return BACKENDS.stream()
                .filter(b -> System.getProperty("tornado." + b + ".priority") != null)
                .max(Comparator.comparingInt(b -> Integer.getInteger("tornado." + b + ".priority", 0)))
                .map(b -> switch (b) {
                    case "metal" -> "Metal";
                    case "cuda" -> "CUDA";
                    case "hip" -> "HIP";
                    default -> "OpenCL";
                })
                .orElse("chosen");
    }

    private static void usage() {
        System.out.println("""
                usage: jitnn [--metal|--cuda|--hip|--opencl|--cpu|--reference] [command] [arguments...]

                commands:
                  check              runs a small matmul and prints the backend it ran on (default)
                  devices            lists TornadoVM's devices, as <driver>:<device>
                  examples           lists the examples
                  <Example> [args]   runs one of jitNN's examples, e.g. MnistMlp or Gpt2TextGeneration

                With no backend option jitNN picks the GPU: Metal, else CUDA, else HIP, else OpenCL, whichever
                has its driver installed; with none, its CPU backend.
                JVM flags go in JBang's -R option, e.g. jbang -R-Djitnn.device=0:1 jitnn@beestream-ai MnistMlp.
                Another jitNN release (0.2.0 or later): jbang -Djitnn.version=<version> jitnn@beestream-ai.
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
     * Every driver is on the class path. TornadoVM runs on the backend ranked first and does not fall
     * back from it, so rank the chosen one first, then the others in jitNN's order. A property set on
     * the command line wins. Without a choice nothing is ranked: jitNN then starts only the backends
     * whose vendor runtime is installed and picks Metal, CUDA, HIP, then OpenCL.
     */
    private static void rankBackend(String backend) {
        List<String> order = new ArrayList<>(BACKENDS);
        order.remove(backend);
        order.addFirst(backend);
        for (int i = 0; i < order.size(); i++) {
            String property = "tornado." + order.get(i) + ".priority";
            if (System.getProperty(property) == null) {
                System.setProperty(property, String.valueOf(order.size() - i));
            }
        }
    }
}
