import blog.BLOGParser;
import blog.Evidence;
import blog.Model;
import java.io.Reader;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;

/** Parse only: inspect the unmodified jar's actual finite enum range. */
public final class InspectRange {
    public static void main(String[] args) throws Exception {
        Model model = new Model();
        try (Reader reader = Files.newBufferedReader(Paths.get(args[0]))) {
            BLOGParser.parseReader(model, new Evidence(), new ArrayList<Object>(), false,
                    reader, args[0], false);
        }
        List values = model.getType("Joint").range();
        StringBuilder names = new StringBuilder();
        int nullIndex = -1;
        for (int i = 0; i < values.size(); i++) {
            if (i > 0) names.append(",");
            names.append("\"").append(values.get(i).toString()).append("\"");
            if (values.get(i) == Model.NULL) nullIndex = i;
        }
        System.out.println("{\"range\":[" + names + "],\"null_index\":" + nullIndex
                + ",\"size\":" + values.size() + "}");
    }
}
