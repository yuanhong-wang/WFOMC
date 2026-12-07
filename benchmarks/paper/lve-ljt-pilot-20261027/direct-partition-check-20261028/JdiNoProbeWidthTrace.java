import com.sun.jdi.*;
import com.sun.jdi.connect.*;
import com.sun.jdi.event.*;
import com.sun.jdi.request.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;

/**
 * Read-only debugger for NoProbePartitionAdapter and the unchanged native LVE JAR.
 * Uses method-entry breakpoints and field reads only: no target method invocation,
 * field writes, oracle replacement, class redefinition, or bytecode modification.
 * Diagnostic execution times are not benchmark observations.
 */
public final class JdiNoProbeWidthTrace {
    private static final Set<String> OPERATORS = Set.of(
        "fove.SummingOut", "fove.Propositionalization", "fove.CountConversion",
        "fove.CountExpansion", "fove.Exponentiation", "fove.Absorption");
    private static final Map<String,Integer> counts = new LinkedHashMap<>();
    private static int maximumGround, maximumCounting, operation, sumOutCalls;

    private static Value field(ObjectReference object, String name) {
        Field f = object.referenceType().fieldByName(name);
        if (f == null) throw new IllegalStateException(object.referenceType().name()+"."+name);
        return object.getValue(f);
    }

    private static List<ObjectReference> list(Value value) {
        if (value == null) return List.of();
        ObjectReference object = (ObjectReference)value;
        String type = object.referenceType().name();
        List<ObjectReference> out = new ArrayList<>();
        if (type.equals("java.util.ArrayList")) {
            int n = ((IntegerValue)field(object,"size")).value();
            ArrayReference data = (ArrayReference)field(object,"elementData");
            for (Value v : data.getValues(0,n)) out.add((ObjectReference)v);
        } else if (type.equals("java.util.LinkedList")) {
            ObjectReference node = (ObjectReference)field(object,"first");
            while (node != null) {
                out.add((ObjectReference)field(node,"item"));
                node = (ObjectReference)field(node,"next");
            }
        } else if (type.equals("java.util.Arrays$ArrayList")) {
            for (Value v : ((ArrayReference)field(object,"a")).getValues())
                out.add((ObjectReference)v);
        } else if (type.equals("java.util.Collections$SingletonList")) {
            out.add((ObjectReference)field(object,"element"));
        } else if (!type.equals("java.util.Collections$EmptyList")) {
            throw new IllegalStateException("Unsupported list representation: "+type);
        }
        return out;
    }

    private static String term(ObjectReference object) {
        String type = object.referenceType().name();
        if (type.equals("blog.LogicalVar")) return ((StringReference)field(object,"name")).value();
        if (type.equals("fove.CountingTerm")) return "#"+object.uniqueID();
        if (!type.equals("blog.FuncAppTerm")) return type+"@"+object.uniqueID();
        StringReference name = (StringReference)field(object,"funcName");
        if (name == null) throw new IllegalStateException("Unnamed compiled FuncAppTerm");
        ArrayReference args = (ArrayReference)field(object,"args");
        if (args.length()==0) return name.value();
        List<String> argumentNames = new ArrayList<>();
        for (Value v : args.getValues()) argumentNames.add(term((ObjectReference)v));
        return name.value()+"("+String.join(",",argumentNames)+")";
    }

    private static int logicalOccurrences(ObjectReference object) {
        String type = object.referenceType().name();
        if (type.equals("blog.LogicalVar")) return 1;
        if (!type.equals("blog.FuncAppTerm")) return 0;
        int total = 0;
        for (Value v : ((ArrayReference)field(object,"args")).getValues())
            total += logicalOccurrences((ObjectReference)v);
        return total;
    }

    private static List<ObjectReference> terms(ObjectReference factor) {
        return list(field(factor,"dimTerms"));
    }

    private static String quote(String value) {
        return "\""+value.replace("\\","\\\\").replace("\"","\\\"")
            .replace("\n","\\n").replace("\r","\\r")+"\"";
    }

    private static String scope(Collection<ObjectReference> terms) {
        Set<String> names = new TreeSet<>();
        int counted=0, parameterized=0;
        for (ObjectReference t : terms) {
            if (t.referenceType().name().equals("fove.CountingTerm")) counted++;
            else if (logicalOccurrences(t)>0) parameterized++;
            names.add(term(t));
        }
        int ground = names.size()-counted-parameterized;
        maximumGround = Math.max(maximumGround,ground);
        maximumCounting = Math.max(maximumCounting,counted);
        List<String> encoded = new ArrayList<>();
        for (String name : names) encoded.add(quote(name));
        return "\"ground\":"+ground+",\"counting\":"+counted
            +",\"parameterized\":"+parameterized+",\"terms\":["
            +String.join(",",encoded)+"]";
    }

    private static void install(VirtualMachine vm, ReferenceType type) {
        String method = type.name().equals("fove.Parfactor") ? "sumOut" : "operate";
        List<Method> methods = type.methodsByName(method);
        if (methods.size()!=1) throw new IllegalStateException("Ambiguous breakpoint: "+type.name());
        BreakpointRequest request = vm.eventRequestManager().createBreakpointRequest(methods.get(0).location());
        request.setSuspendPolicy(EventRequest.SUSPEND_ALL);
        request.enable();
    }

    private static void observe(BreakpointEvent event) throws Exception {
        StackFrame frame = event.thread().frame(0);
        ObjectReference object = frame.thisObject();
        String type = object.referenceType().name();
        if (type.equals("fove.Parfactor")) {
            int index = ((IntegerValue)frame.getArgumentValues().get(0)).value();
            List<ObjectReference> dimensions = terms(object);
            ObjectReference potential = (ObjectReference)field(object,"potential");
            sumOutCalls++;
            System.out.println("{\"event\":\"sum_out_input\",\"operation\":"+operation
                +",\"eliminate\":"+quote(term(dimensions.get(index)))+","+scope(dimensions)
                +",\"potential_class\":"+quote(potential.referenceType().name())+"}");
        } else {
            operation++;
            counts.merge(type,1,Integer::sum);
            if (type.equals("fove.SummingOut")) {
                List<ObjectReference> factors = list(field(object,"pfsToMultiply"));
                if (factors.isEmpty()) throw new IllegalStateException("Native oracle did not initialize summation operands");
                Map<String,ObjectReference> union = new TreeMap<>();
                int free=0;
                for (ObjectReference factor : factors) {
                    free += list(field(factor,"logicalVars")).size();
                    for (ObjectReference t : terms(factor)) union.put(term(t),t);
                }
                System.out.println("{\"event\":\"selected_sum_out\",\"operation\":"+operation
                    +",\"operand_count\":"+factors.size()+",\"operand_logvar_total\":"+free
                    +","+scope(union.values())+"}");
            } else {
                System.out.println("{\"event\":\"operator\",\"operation\":"+operation
                    +",\"class\":"+quote(type)+"}");
            }
        }
        System.out.flush();
    }

    private static Thread copy(InputStream source, Path destination) {
        Thread thread = new Thread(() -> {
            try (OutputStream out=Files.newOutputStream(destination)) { source.transferTo(out); }
            catch (IOException error) { throw new UncheckedIOException(error); }
        });
        thread.start();
        return thread;
    }

    public static void main(String[] args) throws Exception {
        if (args.length!=4) throw new IllegalArgumentException("JdiWidthTrace classpath model.blog n output-prefix");
        LaunchingConnector connector = Bootstrap.virtualMachineManager().defaultConnector();
        Map<String,Connector.Argument> arguments = connector.defaultArguments();
        arguments.get("main").setValue("NoProbePartitionAdapter retain-bit "+args[1]);
        arguments.get("options").setValue("-Xmx1g -cp "+args[0]);
        VirtualMachine vm = connector.launch(arguments);
        Process process = vm.process();
        Thread stdout=copy(process.getInputStream(),Path.of(args[3]+".stdout.log"));
        Thread stderr=copy(process.getErrorStream(),Path.of(args[3]+".stderr.log"));
        Set<String> targets = new HashSet<>(OPERATORS);
        targets.add("fove.Parfactor");
        for (String target : targets) {
            ClassPrepareRequest request=vm.eventRequestManager().createClassPrepareRequest();
            request.addClassFilter(target);
            request.setSuspendPolicy(EventRequest.SUSPEND_ALL);
            request.enable();
        }
        boolean running=true;
        try {
            while (running) {
                EventSet events=vm.eventQueue().remove();
                for (Event event : events) {
                    if (event instanceof ClassPrepareEvent prepared) install(vm,prepared.referenceType());
                    else if (event instanceof BreakpointEvent breakpoint) observe(breakpoint);
                    else if (event instanceof VMDeathEvent || event instanceof VMDisconnectEvent) running=false;
                }
                events.resume();
            }
        } catch (VMDisconnectedException done) { /* normal VM termination */ }
        int exit=process.waitFor();
        stdout.join(); stderr.join();
        List<String> encodedCounts=new ArrayList<>();
        for (var entry : counts.entrySet()) encodedCounts.add(quote(entry.getKey())+":"+entry.getValue());
        System.out.println("{\"event\":\"summary\",\"domain_n\":"+args[2]
            +",\"max_observed_ground\":"+maximumGround+",\"max_observed_counting\":"+maximumCounting
            +",\"sum_out_input_calls\":"+sumOutCalls+",\"target_exit_code\":"+exit
            +",\"operator_counts\":{"+String.join(",",encodedCounts)+"},\"timing_eligible\":false}");
    }
}
