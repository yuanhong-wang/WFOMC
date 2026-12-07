import blog.*;
import common.Util;
import fove.*;
import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;

/**
 * Scoped direct partition check for the connected three-bit sparse model.
 * The native solver JAR, operators, and oracle are unchanged.
 * Keeps the existing variable B0(p1) until native elimination returns, then
 * sums its two UNNORMALIZED weights outside the posterior-query wrapper.
 * Not a general partition interface: independent scalar factors dropped by
 * native SummingOut would require separate accounting in disconnected models.
 */
public final class NoProbePartitionAdapter {
    private static Function unique(Model model, String name) {
        Collection functions=model.getFuncsWithName(name);
        if (functions==null || functions.size()!=1)
            throw new IllegalArgumentException("Expected exactly one function: "+name);
        return (Function)functions.iterator().next();
    }

    public static void main(String[] args) throws Exception {
        if (args.length!=2 || !(args[0].equals("retain-bit") || args[0].equals("eliminate-all")))
            throw new IllegalArgumentException("NoProbePartitionAdapter retain-bit|eliminate-all model.blog");
        Util.setVerbose(false);
        test.Statistics.getInstance().clear();
        Model model=new Model();
        Evidence evidence=new Evidence();
        List<Object> queries=new ArrayList<>();
        try (Reader reader=Files.newBufferedReader(Path.of(args[1]),StandardCharsets.UTF_8)) {
            BLOGParser.parseReader(model,evidence,queries,false,reader,args[1],false);
        }
        if (!queries.isEmpty() || !evidence.getSymbolEvidence().isEmpty()
                || !evidence.getValueEvidence().isEmpty() || !evidence.getNotParsedValueEvidence().isEmpty())
            throw new IllegalArgumentException("No queries or evidence permitted");
        Collection probes=model.getFuncsWithName("Probe");
        if (probes!=null && !probes.isEmpty()) throw new IllegalArgumentException("Probe must be absent");
        if (!model.checkTypesAndScope() || !model.checkCompleteness()
                || !evidence.checkTypesAndScope(model,false))
            throw new IllegalArgumentException("Model checks failed");
        FuncAppTerm retained=new FuncAppTerm(unique(model,"B0"),new FuncAppTerm(unique(model,"p1")));
        if (!retained.checkTypesAndScope(model,Collections.emptyMap())) throw new IllegalArgumentException("Retained variable invalid");
        if (model.compile()+evidence.compile()+retained.compile(new LinkedHashSet())!=0)
            throw new IllegalArgumentException("Compilation failed");
        Properties properties=new Properties();
        properties.setProperty("alpha","0");
        properties.setProperty("ondemand","false");
        properties.setProperty("parameterised","false");
        LiftedVarElim engine=new LiftedVarElim(model,properties);
        engine.setEvidence(evidence);
        Set<Parfactor> factors=new LinkedHashSet<>(engine.getPMN().getParfactors());
        List<Term> keep=args[0].equals("retain-bit") ? Collections.singletonList(retained) : Collections.emptyList();
        // The two Booleans enable splitting on retained terms and disable verbose output.
        // This uses the JAR's own default oracle; no operation selection is overridden.
        LiftedVarElim.liftedElim(factors,new GroundQuery(keep),keep,true,false);
        Parfactor result=Parfactor.multiply(new ArrayList<>(factors));
        if (keep.isEmpty()) {
            System.out.println("{\"mode\":\"eliminate-all\",\"remaining_factor_count\":"+factors.size()
                +",\"remaining_dimension_count\":"+result.dimTerms().size()
                +",\"returned_scalar\":"+result.potential().getValue(Collections.emptyList())
                +",\"scalar_loss_control\":true,\"timing_eligible\":false}");
        } else {
            if (!result.logicalVars().isEmpty() || result.dimTerms().size()!=1
                    || !result.dimTerms().get(0).equals(retained))
                throw new IllegalStateException("Expected only retained B0(p1): "+result);
            double t=result.potential().getValue(Collections.singletonList(Boolean.TRUE));
            double f=result.potential().getValue(Collections.singletonList(Boolean.FALSE));
            System.out.println("{\"mode\":\"retain-bit\",\"retained\":\"B0(p1)\",\"unnormalized_true\":"+t
                +",\"unnormalized_false\":"+f+",\"z\":"+(t+f)
                +",\"remaining_factor_count\":"+factors.size()+",\"timing_eligible\":false}");
        }
    }
}
