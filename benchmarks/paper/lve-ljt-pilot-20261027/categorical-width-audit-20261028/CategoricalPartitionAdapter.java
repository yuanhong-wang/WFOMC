import blog.*;
import common.Util;
import fove.*;
import java.io.Reader;
import java.lang.reflect.Field;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;

/** Exact-eight categorical input; unchanged native JAR and default oracle. */
public final class CategoricalPartitionAdapter {
    private static Function unique(Model model,String name) {
        Collection functions=model.getFuncsWithName(name);
        if (functions==null || functions.size()!=1) throw new IllegalArgumentException(name);
        return (Function)functions.iterator().next();
    }
    private static String counters() throws Exception {
        Object stats=test.Statistics.getInstance();
        List<String> entries=new ArrayList<>();
        for (String name:List.of("opsSO","opsCC","opsCE","opsPr","opsSp")) {
            Field f=stats.getClass().getDeclaredField(name); f.setAccessible(true);
            entries.add("\""+name+"\":"+f.getLong(stats));
        }
        return "{"+String.join(",",entries)+"}";
    }
    public static void main(String[] args) throws Exception {
        if (args.length<2 || args.length>3) throw new IllegalArgumentException("retain-cell|eliminate-all model [verbose]");
        boolean retain=args[0].equals("retain-cell");
        if (!retain && !args[0].equals("eliminate-all")) throw new IllegalArgumentException(args[0]);
        Util.setVerbose(args.length==3 && args[2].equals("verbose"));
        test.Statistics.getInstance().clear();
        Model model=new Model(); Evidence evidence=new Evidence(); List queries=new ArrayList();
        try (Reader reader=Files.newBufferedReader(Path.of(args[1]),StandardCharsets.UTF_8)) {
            BLOGParser.parseReader(model,evidence,queries,false,reader,args[1],false);
        }
        if (!queries.isEmpty() || !evidence.getSymbolEvidence().isEmpty()
                || !evidence.getValueEvidence().isEmpty() || !evidence.getNotParsedValueEvidence().isEmpty())
            throw new IllegalArgumentException("No queries or evidence");
        Collection probes=model.getFuncsWithName("Probe");
        if (probes!=null && !probes.isEmpty()) throw new IllegalArgumentException("Probe must be absent");
        if (!model.checkTypesAndScope() || !model.checkCompleteness() || !evidence.checkTypesAndScope(model,false))
            throw new IllegalArgumentException("Semantic checks failed");
        List range=model.getType("Cell").range();
        if (range.size()!=8 || range.get(7)!=Model.NULL) throw new IllegalArgumentException("Expected c1..c7,NULL exactly");
        FuncAppTerm kept=new FuncAppTerm(unique(model,"TypeOf"),new FuncAppTerm(unique(model,"p1")));
        if (!kept.checkTypesAndScope(model,Collections.emptyMap())) throw new IllegalArgumentException("Invalid retained term");
        if (model.compile()+evidence.compile()+kept.compile(new LinkedHashSet())!=0)
            throw new IllegalArgumentException("Compilation failed");
        System.out.println("{\"event\":\"input\",\"native_range_size\":8,\"null_index\":7,\"null_represents_cell\":8,\"probe\":false}");
        Properties props=new Properties();
        props.setProperty("alpha","0"); props.setProperty("ondemand","false"); props.setProperty("parameterised","false");
        LiftedVarElim engine=new LiftedVarElim(model,props); engine.setEvidence(evidence);
        Set<Parfactor> factors=new LinkedHashSet<>(engine.getPMN().getParfactors());
        List<Term> keep=retain?Collections.singletonList(kept):Collections.emptyList();
        try {
            LiftedVarElim.liftedElim(factors,new GroundQuery(keep),keep,true,false);
            Parfactor result=Parfactor.multiply(new ArrayList<>(factors));
            if (retain) {
                if (!result.logicalVars().isEmpty() || result.dimTerms().size()!=1 || !result.dimTerms().get(0).equals(kept))
                    throw new IllegalStateException("Unexpected residual: "+result);
                double z=0; List<String> bins=new ArrayList<>();
                for (Object value:range) {
                    double bin=result.potential().getValue(Collections.singletonList(value));
                    bins.add(Double.toString(bin)); z+=bin;
                }
                System.out.println("{\"event\":\"result\",\"mode\":\"retain-cell\",\"z\":"+z
                    +",\"unnormalized_bins\":["+String.join(",",bins)+"],\"counters\":"+counters()+",\"timing_eligible\":false}");
            } else {
                System.out.println("{\"event\":\"result\",\"mode\":\"eliminate-all\",\"residual_scalar\":"
                    +result.potential().getValue(Collections.emptyList())+",\"scalar_discarded_by_native_code\":true,\"counters\":"+counters()+",\"timing_eligible\":false}");
            }
        } catch(Throwable failure) {
            System.out.println("{\"event\":\"failure\",\"counters\":"+counters()+",\"timing_eligible\":false}");
            throw failure;
        }
    }
}
