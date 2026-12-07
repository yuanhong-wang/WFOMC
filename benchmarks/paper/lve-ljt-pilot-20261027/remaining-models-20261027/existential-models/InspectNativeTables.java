import blog.BLOGParser;
import blog.Evidence;
import blog.Model;
import fove.CountingTerm;
import fove.Histogram;
import fove.Parfactor;
import java.io.Reader;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** Parse/compile only; verify the actual jar's row-histogram table indexing. */
public final class InspectNativeTables {
    public static void main(String[] args) throws Exception {
        Model model = new Model();
        Evidence evidence = new Evidence();
        List queries = new ArrayList();
        try (Reader reader = Files.newBufferedReader(Paths.get(args[0]))) {
            BLOGParser.parseReader(model,evidence,queries,false,reader,args[0],false);
        }
        if (!model.checkTypesAndScope() || model.compile()!=0) {
            throw new IllegalStateException("Native model checks failed");
        }
        int n=Integer.parseInt(args[1]);
        for (Parfactor factor : model.getParfactors()) {
            if (factor.dimTerms().size()==2 && factor.dimTerms().get(1) instanceof CountingTerm) {
                double zero=factor.potential().getValue(Arrays.asList(Boolean.TRUE,new Histogram(new int[]{0,n})));
                double all=factor.potential().getValue(Arrays.asList(Boolean.TRUE,new Histogram(new int[]{n,0})));
                double reference=factor.potential().getValue(Arrays.asList(Boolean.FALSE,new Histogram(new int[]{0,n})));
                System.out.println("native_row_table true_all_false="+zero+" true_all_true="+all+" false_all_false="+reference);
                if (zero!=0 || all!=1 || reference!=1) {
                    throw new IllegalStateException("Native histogram indexing disagrees with encoding");
                }
            }
        }
    }
}
