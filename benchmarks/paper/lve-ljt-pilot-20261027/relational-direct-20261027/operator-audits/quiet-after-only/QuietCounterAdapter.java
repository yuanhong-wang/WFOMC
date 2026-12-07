import java.lang.reflect.Field;

/** Post-execution observation only; the unchanged adapter owns all inference. */
public final class QuietCounterAdapter {
    public static void main(String[] args) throws Exception {
        try {
            CountAdapter.main(args);
        } finally {
            Object statistics = test.Statistics.getInstance();
            String[] names = {"ops", "opsSO", "opsCC", "opsCE", "opsPr", "opsAb", "opsSp"};
            StringBuilder result = new StringBuilder("QUIET_AFTER_COUNTERS {");
            for (int i = 0; i < names.length; i++) {
                Field field = statistics.getClass().getDeclaredField(names[i]);
                field.setAccessible(true);
                if (i > 0) result.append(',');
                result.append('"').append(names[i]).append("\":").append(field.getLong(statistics));
            }
            System.out.println(result.append('}').toString());
        }
    }
}
