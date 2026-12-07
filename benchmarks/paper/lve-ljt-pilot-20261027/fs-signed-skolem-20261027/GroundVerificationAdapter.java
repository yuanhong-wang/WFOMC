import blog.ArgSpecQuery;
import blog.BLOGParser;
import blog.BuiltInTypes;
import blog.Evidence;
import blog.FuncAppTerm;
import blog.Function;
import blog.InferenceEngine;
import blog.Model;
import common.Util;
import ve.VarElimEngine;
import java.io.Reader;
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
 * Ground-VE verification copy of the frozen CountAdapter for the same unmodified JAR.
 * Only the engine selection changes to official ve.VarElimEngine; parsing and
 * posterior capture are preserved. Verification only, not a timing benchmark.
 *
 * Input must define one global Boolean Probe with the desired original weight
 * function when true and a known reference weight function when false. Both
 * engines execute their normal answerQueries(). The adapter only captures the
 * posterior Factor supplied to the native query API; it changes no operators,
 * factors, elimination choices, normalization, or solver bytecode.
 *
 * For the eight-cell pilot ONLY, optional argument n identifies the neutral
 * reference partition function 8^n, giving Z = 8^n P(Probe)/P(not Probe).
 * Both posterior bins are read directly, never via 1-P(Probe).
 * Without n this reports probabilities/odds only and z is null.
 * Deliberately rejects evidence. Input query statements are checked but replaced
 * by precisely one query of Probe so both engines perform the same task.
 */
public final class GroundVerificationAdapter {
    private static final class CapturingQuery extends ArgSpecQuery {
        Factor posterior;

        CapturingQuery(FuncAppTerm term) {
            super(term);
        }

        @Override
        public void setPosterior(Factor value) {
            posterior = value;
            super.setPosterior(value);
        }
    }

    private static String jsonNumber(double value) {
        return Double.isFinite(value) ? Double.toString(value) : "null";
    }

    private static Properties properties(int alpha) {
        Properties properties = new Properties();
        properties.setProperty("alpha", Integer.toString(alpha));
        properties.setProperty("ondemand", "false");
        properties.setProperty("parameterised", "false");
        return properties;
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 2 || args.length > 4
                || !args[0].equals("ve")) {
            throw new IllegalArgumentException(
                    "Usage: GroundVerificationAdapter ve model.blog [eight_cell_domain_n] [alpha]");
        }
        long started = System.nanoTime();
        int n = args.length >= 3 ? Integer.parseInt(args[2]) : -1;
        if (args.length >= 3 && n < 1) {
            throw new IllegalArgumentException("eight_cell_domain_n must be positive");
        }
        int alpha = args.length == 4 ? Integer.parseInt(args[3]) : 0;
        Util.setVerbose(false);
        test.Statistics.getInstance().clear();
        Model model = new Model();
        Evidence evidence = new Evidence();
        List<Object> originalQueries = new ArrayList<Object>();
        // This matches blog.Main.setup's parse/check/compile sequence.
        try (Reader reader = Files.newBufferedReader(Paths.get(args[1]), StandardCharsets.UTF_8)) {
            BLOGParser.parseReader(model, evidence, originalQueries, false, reader, args[1], false);
        }
        if (!model.checkTypesAndScope() || !model.checkCompleteness()
                || !evidence.checkTypesAndScope(model, false)) {
            throw new IllegalArgumentException("Model/evidence semantic checks failed");
        }
        if (!evidence.getSymbolEvidence().isEmpty() || !evidence.getValueEvidence().isEmpty()
                || !evidence.getNotParsedValueEvidence().isEmpty()) {
            throw new IllegalArgumentException("This pilot adapter requires no evidence");
        }
        Collection probeFunctions = model.getFuncsWithName("Probe");
        if (probeFunctions == null || probeFunctions.size() != 1) {
            throw new IllegalArgumentException("Model must define exactly one global Boolean Probe");
        }
        Function probeFunction = (Function) probeFunctions.iterator().next();
        FuncAppTerm probeTerm = new FuncAppTerm(probeFunction);
        if (probeTerm.getArgs().length != 0 || probeTerm.getType() != BuiltInTypes.BOOLEAN) {
            throw new IllegalArgumentException("Probe must be a zero-argument Boolean random function");
        }
        CapturingQuery query = new CapturingQuery(probeTerm);
        int errors = model.compile() + evidence.compile();
        for (Object queryObject : originalQueries) {
            blog.Query originalQuery = (blog.Query) queryObject;
            if (!originalQuery.checkTypesAndScope(model)) {
                throw new IllegalArgumentException("Input query failed semantic checks");
            }
            errors += originalQuery.compile();
        }
        if (!query.checkTypesAndScope(model)) {
            throw new IllegalArgumentException("Probe query failed semantic checks");
        }
        errors += query.compile();
        if (errors != 0) {
            throw new IllegalArgumentException("Compilation reported " + errors + " errors");
        }
        long parsed = System.nanoTime();
        Properties properties = properties(alpha);
        InferenceEngine engine = new VarElimEngine(model, properties);
        engine.setEvidence(evidence);
        engine.setQueries(Collections.singletonList(query));
        long constructed = System.nanoTime();
        engine.answerQueries();
        long finished = System.nanoTime();
        if (query.posterior == null || query.posterior.getRandomVars().size() != 1) {
            throw new IllegalStateException("Native engine did not provide a unary Probe posterior");
        }
        Potential posterior = query.posterior.getPotential();
        double probabilityTrue = posterior.getValue(Collections.singletonList(Boolean.TRUE));
        double probabilityFalse = posterior.getValue(Collections.singletonList(Boolean.FALSE));
        double odds = probabilityTrue / probabilityFalse;
        double logZ = n > 0 ? n * Math.log(8.0) + Math.log(probabilityTrue)
                - Math.log(probabilityFalse) : Double.NaN;
        double z = n > 0 ? Math.exp(logZ) : Double.NaN;
        String status = !Double.isFinite(probabilityTrue) || !Double.isFinite(probabilityFalse)
                || probabilityTrue < 0 || probabilityFalse <= 0 ? "invalid_posterior"
                : n > 0 && !Double.isFinite(z) ? "nonfinite_z" : "ok";
        System.out.println("{\"engine\":\"" + args[0] + "\",\"status\":\"" + status
                + "\",\"prob_true\":" + jsonNumber(probabilityTrue)
                + ",\"prob_false\":" + jsonNumber(probabilityFalse)
                + ",\"posterior_sum\":" + jsonNumber(probabilityTrue + probabilityFalse)
                + ",\"odds\":" + jsonNumber(odds) + ",\"z\":" + jsonNumber(z)
                + ",\"log_z\":" + jsonNumber(logZ) + ",\"reference_z0\":"
                + jsonNumber(n > 0 ? Math.pow(8.0, n) : Double.NaN)
                + ",\"domain_n\":" + n + ",\"alpha\":" + alpha
                + ",\"parse_s\":" + ((parsed - started) / 1.0e9)
                + ",\"construct_s\":" + ((constructed - parsed) / 1.0e9)
                + ",\"inference_s\":" + ((finished - constructed) / 1.0e9)
                + ",\"total_s\":" + ((finished - started) / 1.0e9)
                + ",\"input_queries_replaced\":" + originalQueries.size() + "}");
    }
}

