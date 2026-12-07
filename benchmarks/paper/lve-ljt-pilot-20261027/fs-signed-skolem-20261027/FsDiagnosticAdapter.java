import blog.ArgSpecQuery;
import blog.BLOGParser;
import blog.BuiltInTypes;
import blog.Evidence;
import blog.FuncAppTerm;
import blog.Function;
import blog.InferenceEngine;
import blog.Model;
import blog.Query;
import blog.Term;
import common.Util;
import fove.CountingTerm;
import fove.LiftedVarElim;
import fove.Parfactor;
import fojt.LiftedJTEngine;
import java.io.Reader;
import java.lang.reflect.Field;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.List;
import java.util.Properties;
import ve.Factor;
import ve.Potential;

/**
 * Observation-only native diagnostics. Never use its elapsed times as benchmarks.
 * No operator, oracle, potential, JAR bytecode, or native control flow is replaced.
 * Reflection is limited to reading the existing Statistics singleton counters.
 */
public final class FsDiagnosticAdapter {
    private static volatile String observedPhase = "setup";
    private static volatile boolean resultPrinted;
    private static final class CapturingQuery extends ArgSpecQuery {
        Factor posterior;
        CapturingQuery(FuncAppTerm term) { super(term); }
        @Override public void setPosterior(Factor value) {
            posterior = value;
            super.setPosterior(value);
        }
    }

    private static String quote(String value) {
        StringBuilder out = new StringBuilder("\"");
        for (int i = 0; i < value.length(); i++) {
            char c = value.charAt(i);
            if (c == '\\' || c == '"') out.append('\\').append(c);
            else if (c == '\n') out.append("\\n");
            else if (c == '\r') out.append("\\r");
            else if (c == '\t') out.append("\\t");
            else if (c < 32) out.append(String.format("\\u%04x", (int) c));
            else out.append(c);
        }
        return out.append('"').toString();
    }

    private static String number(double value) {
        return Double.isFinite(value) ? Double.toString(value) : "null";
    }

    private static String counters() throws Exception {
        Object statistics = test.Statistics.getInstance();
        String[] names = {"ops", "opsSO", "opsCC", "opsCE", "opsPr", "opsAb", "opsSp"};
        StringBuilder result = new StringBuilder("{");
        for (int i = 0; i < names.length; i++) {
            Field field = statistics.getClass().getDeclaredField(names[i]);
            field.setAccessible(true);
            if (i > 0) result.append(',');
            result.append(quote(names[i])).append(':').append(field.getLong(statistics));
        }
        return result.append('}').toString();
    }

    private static String symbolicSnapshot(Collection<Parfactor> factors) {
        StringBuilder out = new StringBuilder("[");
        int i = 0;
        for (Parfactor factor : factors) {
            if (i++ > 0) out.append(',');
            int counted = 0;
            out.append("{\"declared_logvar_count\":").append(factor.logicalVars().size())
               .append(",\"dimension_count\":").append(factor.numDimTerms())
               .append(",\"constraint\":").append(quote(factor.constraint().toString()))
               .append(",\"terms\":[");
            int j = 0;
            for (Term term : factor.dimTerms()) {
                if (j++ > 0) out.append(',');
                if (term instanceof CountingTerm) counted++;
                out.append("{\"class\":").append(quote(term.getClass().getName()))
                   .append(",\"term\":").append(quote(term.toString()))
                   .append(",\"free_logvar_count\":").append(term.getFreeVars().size());
                if (term instanceof FuncAppTerm)
                    out.append(",\"predicate_argument_count\":")
                       .append(((FuncAppTerm) term).getArgs().length);
                out.append('}');
            }
            out.append("],\"counting_dimension_count\":").append(counted)
               .append(",\"potential_dimension_count\":")
               .append(factor.potential().getDims().size())
               .append(",\"potential_entry_count\":").append(factor.potential().size())
               .append('}');
        }
        return out.append(']').toString();
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 2 || args.length > 3
                || !(args[0].equals("lve") || args[0].equals("ljt")))
            throw new IllegalArgumentException("Usage: FsDiagnosticAdapter lve|ljt model.blog [alpha]");
        int alpha = args.length == 3 ? Integer.parseInt(args[2]) : 0;
        Util.setVerbose(true);
        test.Statistics.getInstance().clear();
        Runtime.getRuntime().addShutdownHook(new Thread(() -> {
            try {
                System.out.println("FS_DIAGNOSTIC_SHUTDOWN {\"phase\":" + quote(observedPhase)
                        + ",\"result_printed\":" + resultPrinted + ",\"counters\":" + counters()
                        + ",\"counter_snapshot_may_race_native_thread\":true}");
            } catch (Exception error) {
                System.err.println("FS_DIAGNOSTIC_SHUTDOWN_ERROR " + error);
            }
        }, "read-only-native-statistics-snapshot"));
        Model model = new Model();
        Evidence evidence = new Evidence();
        List<Object> originalQueries = new ArrayList<Object>();
        try (Reader reader = Files.newBufferedReader(Paths.get(args[1]), StandardCharsets.UTF_8)) {
            BLOGParser.parseReader(model, evidence, originalQueries, false, reader, args[1], false);
        }
        if (!model.checkTypesAndScope() || !model.checkCompleteness()
                || !evidence.checkTypesAndScope(model, false))
            throw new IllegalArgumentException("Model/evidence semantic checks failed");
        if (!evidence.getSymbolEvidence().isEmpty() || !evidence.getValueEvidence().isEmpty()
                || !evidence.getNotParsedValueEvidence().isEmpty())
            throw new IllegalArgumentException("Diagnostic requires no evidence, matching timing adapter");
        Collection functions = model.getFuncsWithName("Probe");
        if (functions == null || functions.size() != 1)
            throw new IllegalArgumentException("Exactly one global Boolean Probe is required");
        FuncAppTerm probe = new FuncAppTerm((Function) functions.iterator().next());
        if (probe.getArgs().length != 0 || probe.getType() != BuiltInTypes.BOOLEAN)
            throw new IllegalArgumentException("Probe must be a zero-argument Boolean random function");
        CapturingQuery query = new CapturingQuery(probe);
        int errors = model.compile() + evidence.compile();
        for (Object object : originalQueries) {
            Query inputQuery = (Query) object;
            if (!inputQuery.checkTypesAndScope(model))
                throw new IllegalArgumentException("Input query failed semantic checks");
            errors += inputQuery.compile();
        }
        if (!query.checkTypesAndScope(model))
            throw new IllegalArgumentException("Probe query failed semantic checks");
        errors += query.compile();
        if (errors != 0) throw new IllegalArgumentException("Compilation errors: " + errors);

        Properties properties = new Properties();
        properties.setProperty("alpha", Integer.toString(alpha));
        properties.setProperty("ondemand", "false");
        properties.setProperty("parameterised", "false");
        String phase = "construct";
        observedPhase = phase;
        Throwable failure = null;
        try {
            InferenceEngine engine = args[0].equals("lve")
                    ? new LiftedVarElim(model, properties) : new LiftedJTEngine(model, properties);
            engine.setEvidence(evidence);
            engine.setQueries(Collections.singletonList(query));
            System.out.println("FS_DIAGNOSTIC_INPUT " + symbolicSnapshot(
                    ((LiftedVarElim) engine).getPMN().getParfactors()));
            System.out.println("FS_DIAGNOSTIC_COUNTERS_BEFORE " + counters());
            phase = "answerQueries";
            observedPhase = phase;
            engine.answerQueries();
            phase = "complete";
            observedPhase = phase;
        } catch (Throwable error) {
            failure = error;
        } finally {
            double pt = Double.NaN, pf = Double.NaN;
            if (query.posterior != null && query.posterior.getRandomVars().size() == 1) {
                Potential posterior = query.posterior.getPotential();
                pt = posterior.getValue(Collections.singletonList(Boolean.TRUE));
                pf = posterior.getValue(Collections.singletonList(Boolean.FALSE));
            }
            System.out.println("FS_DIAGNOSTIC_RESULT {\"engine\":" + quote(args[0])
                    + ",\"alpha\":" + alpha + ",\"phase\":" + quote(phase)
                    + ",\"status\":" + quote(failure != null ? "error"
                        : !Double.isFinite(pt) || !Double.isFinite(pf) || pt < 0 || pf <= 0
                            ? "invalid_posterior" : "ok")
                    + ",\"error\":" + (failure == null ? "null" : quote(failure.toString()))
                    + ",\"prob_true\":" + number(pt) + ",\"prob_false\":" + number(pf)
                    + ",\"counters\":" + counters()
                    + ",\"complete_intermediate_arity_trace\":false"
                    + ",\"max_intermediate_factor_arity\":null"
                    + ",\"timing_eligible\":false}");
            resultPrinted = true;
        }
        if (failure != null) {
            failure.printStackTrace(System.err);
            System.exit(1);
        }
    }
}
