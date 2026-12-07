import com.sun.jdi.*;
import com.sun.jdi.connect.*;
import com.sun.jdi.event.*;
import com.sun.jdi.request.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;

/**
 * Read-only debugger for CategoricalPartitionAdapter and the unchanged native LVE JAR.
 * Uses method-entry breakpoints and field reads only: no target method invocation,
 * field writes, oracle replacement, class redefinition, or bytecode modification.
 * Diagnostic execution times are not benchmark observations.
 */
public final class CategoricalWidthTrace {
    private static final Set<String> OPERATORS = Set.of(
        "fove.SummingOut", "fove.Propositionalization", "fove.CountConversion",
        "fove.CountExpansion", "fove.Exponentiation", "fove.Absorption");
    private static final Map<String,Integer> counts = new LinkedHashMap<>();
    private static int maximumGround, maximumCounting, maximumRepresentativeOrdinary, operation, sumOutCalls;
    private static boolean updateMaxima=true;
    private record Active(ObjectReference object, int operation, String type) {}
    private static final Map<Long, Active> active=new HashMap<>();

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
        if (type.equals("fove.CountingTerm")) {
            List<String> bound=new ArrayList<>(), sub=new ArrayList<>();
            for(ObjectReference v:list(field(object,"vars"))) bound.add(term(v));
            for(ObjectReference v:list(field(object,"subTerms"))) sub.add(term(v));
            return "#"+object.uniqueID()+"["+String.join(",",bound)+";"+String.join(",",sub)+";"+constraint((ObjectReference)field(object,"constraint"))+"]";
        }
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

    private static List<ObjectReference[]> entries(ObjectReference map) {
        List<ObjectReference[]> out=new ArrayList<>();
        ArrayReference table=(ArrayReference)field(map,"table");
        if(table==null) return out;
        for(Value value:table.getValues()) {
            ObjectReference node=(ObjectReference)value;
            while(node!=null) {
                out.add(new ObjectReference[]{(ObjectReference)field(node,"key"),(ObjectReference)field(node,"value")});
                node=(ObjectReference)field(node,"next");
            }
        }
        return out;
    }
    private static List<ObjectReference> set(ObjectReference object) {
        if(object.referenceType().name().equals("java.util.Collections$EmptySet")) return List.of();
        List<ObjectReference> result=new ArrayList<>();
        for(ObjectReference[] entry:entries((ObjectReference)field(object,"map"))) result.add(entry[0]);
        return result;
    }
    private static String constraint(ObjectReference object) {
        List<String> pieces=new ArrayList<>();
        for(ObjectReference[] entry:entries((ObjectReference)field(object,"excluded"))) {
            List<String> excluded=new ArrayList<>();
            for(ObjectReference value:set(entry[1])) excluded.add(term(value));
            Collections.sort(excluded);
            pieces.add(term(entry[0])+"!={"+String.join(",",excluded)+"}");
        }
        Collections.sort(pieces);
        return String.join(";",pieces);
    }
    private static Set<String> free(ObjectReference object) {
        Set<String> result=new TreeSet<>();
        String type=object.referenceType().name();
        if(type.equals("blog.LogicalVar")) result.add(term(object));
        else if(type.equals("blog.FuncAppTerm")) {
            for(Value arg:((ArrayReference)field(object,"args")).getValues()) result.addAll(free((ObjectReference)arg));
        } else if(type.equals("fove.CountingTerm")) {
            for(ObjectReference sub:list(field(object,"subTerms"))) result.addAll(free(sub));
            for(ObjectReference[] entry:entries((ObjectReference)field((ObjectReference)field(object,"constraint"),"excluded"))) {
                result.addAll(free(entry[0]));
                for(ObjectReference value:set(entry[1])) result.addAll(free(value));
            }
            for(ObjectReference bound:list(field(object,"vars"))) result.remove(term(bound));
        }
        return result;
    }
    private static String scope(Collection<ObjectReference> dimensions) {
        List<String> names=new ArrayList<>(), countedMetadata=new ArrayList<>();
        int counted=0, parameterized=0, freeCounted=0;
        for(ObjectReference t:dimensions) {
            names.add(quote(term(t)));
            Set<String> free=free(t);
            if(t.referenceType().name().equals("fove.CountingTerm")) {
                counted++;
                if(!free.isEmpty()) freeCounted++;
                List<String> freeNames=new ArrayList<>();
                for(String name:free) freeNames.add(quote(name));
                countedMetadata.add("{\"term\":"+quote(term(t))+",\"free_logvars\":["+String.join(",",freeNames)+"]}");
            } else if(!free.isEmpty()) parameterized++;
        }
        int ordinary=dimensions.size()-counted;
        int ground=ordinary-parameterized;
        if(updateMaxima) {
            maximumGround=Math.max(maximumGround,ground);
            maximumCounting=Math.max(maximumCounting,counted);
            maximumRepresentativeOrdinary=Math.max(maximumRepresentativeOrdinary,ordinary);
        }
        return "\"ground\":"+ground+",\"ordinary_dimensions\":"+ordinary+",\"counting\":"+counted
            +",\"parameterized\":"+parameterized+",\"parameterized_counting\":"+freeCounted
            +",\"terms\":["+String.join(",",names)+"],\"counting_terms\":["+String.join(",",countedMetadata)+"]";
    }
    private static void snapshot(ObjectReference operator,int number,String stage) {
        for(ObjectReference factor:set((ObjectReference)field(operator,"parfactors"))) {
            List<String> logical=new ArrayList<>();
            for(ObjectReference variable:list(field(factor,"logicalVars"))) logical.add(quote(term(variable)));
            System.out.println("{\"event\":\"factor\",\"operation\":"+number+",\"stage\":"+quote(stage)
                +",\"operator\":"+quote(operator.referenceType().name())+",\"logical_vars\":["+String.join(",",logical)+"],"
                +scope(terms(factor))+",\"constraint\":"+quote(constraint((ObjectReference)field(factor,"constraint")))+"}");
        }
    }
    private static void install(VirtualMachine vm, ReferenceType type) {
        String method = type.name().equals("fove.Parfactor") ? "sumOut" : "operate";
        List<Method> methods = type.methodsByName(method);
        if (methods.size()!=1) throw new IllegalStateException("Ambiguous breakpoint: "+type.name());
        BreakpointRequest request = vm.eventRequestManager().createBreakpointRequest(methods.get(0).location());
        request.setSuspendPolicy(EventRequest.SUSPEND_ALL);
        request.enable();
        if(!type.name().equals("fove.Parfactor")) {
            Method m=methods.get(0); byte[] code=m.bytecodes();
            if((code[code.length-1]&255)!=177) throw new IllegalStateException("Expected terminal void return");
            BreakpointRequest returned=vm.eventRequestManager().createBreakpointRequest(m.locationOfCodeIndex(code.length-1));
            returned.setSuspendPolicy(EventRequest.SUSPEND_ALL); returned.enable();
        }
    }

    private static void observe(BreakpointEvent event) throws Exception {
        StackFrame frame = event.thread().frame(0);
        ObjectReference object = frame.thisObject();
        String type = object.referenceType().name();
        if(!type.equals("fove.Parfactor") && event.location().codeIndex()!=event.location().method().location().codeIndex()) {
            Active current=active.remove(event.thread().uniqueID());
            if(current==null || !current.type().equals(type)) throw new IllegalStateException("Missing selected operator entry");
            snapshot(current.object(),current.operation(),"after");
            return;
        }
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
            snapshot(object,operation,"before");
            active.put(event.thread().uniqueID(),new Active(object,operation,type));
            if(type.equals("fove.CountConversion")) {
                ObjectReference phi=(ObjectReference)field(object,"phi");
                ObjectReference counted=(ObjectReference)field(object,"termToCount");
                System.out.println("{\"event\":\"conversion_source\",\"operation\":"+operation+",\"counted_atom\":"+quote(term(counted))
                    +",\"constraint\":"+quote(constraint((ObjectReference)field(phi,"constraint")))+","+scope(terms(phi))+"}");
            }
            if (type.equals("fove.SummingOut")) {
                List<ObjectReference> factors = list(field(object,"pfsToMultiply"));
                if (factors.isEmpty()) throw new IllegalStateException("Native oracle did not initialize summation operands");
                Map<String,ObjectReference> union = new TreeMap<>();
                int free=0;
                for (ObjectReference factor : factors) {
                    free += list(field(factor,"logicalVars")).size();
                    for (ObjectReference t : terms(factor)) union.put(term(t),t);
                }
                updateMaxima=false;
                System.out.println("{\"event\":\"selected_sum_out\",\"operation\":"+operation
                    +",\"operand_count\":"+factors.size()+",\"operand_logvar_total\":"+free
                    +","+scope(union.values())+",\"object_identity_union_only\":true}");
                updateMaxima=true;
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
        if (args.length<4 || args.length>5) throw new IllegalArgumentException("JdiWidthTrace classpath model.blog n output-prefix");
        LaunchingConnector connector = Bootstrap.virtualMachineManager().defaultConnector();
        Map<String,Connector.Argument> arguments = connector.defaultArguments();
        arguments.get("main").setValue("CategoricalPartitionAdapter "+(args.length==5?args[4]:"retain-cell")+" "+args[1]);
        String heap=System.getProperty("width.target.heap","1g");
        arguments.get("options").setValue("-Xmx"+heap+" -cp "+args[0]);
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
            +",\"target_heap\":"+quote(heap)+",\"max_observed_ground\":"+maximumGround+",\"max_observed_counting\":"+maximumCounting
            +",\"max_representative_ordinary\":"+maximumRepresentativeOrdinary+",\"sum_out_input_calls\":"+sumOutCalls+",\"target_exit_code\":"+exit
            +",\"operator_counts\":{"+String.join(",",encodedCounts)+"},\"timing_eligible\":false}");
    }
}
