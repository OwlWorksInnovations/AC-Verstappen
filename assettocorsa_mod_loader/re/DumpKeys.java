// Ghidra headless script: find code that references AC car-physics ini keys
// (ASCII or UTF-16), decompile each referencing function, write results to <outdir>.
// @category cmod
import ghidra.app.script.GhidraScript;
import ghidra.app.decompiler.*;
import ghidra.program.model.address.*;
import ghidra.program.model.listing.*;
import ghidra.program.model.mem.*;
import ghidra.program.model.symbol.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;

public class DumpKeys extends GhidraScript {
    static final String[] KEYS = {
        "TOTALMASS", "INERTIA", "DY_REF", "DX_REF", "FZ0", "DY0", "DX0", "LS_EXPY", "LS_EXPX",
        "CL_GAIN", "CD_GAIN", "MAX_TORQUE", "LIMITER", "MAX_BOOST", "power.lut", "FRONT_SHARE",
        "tyres.ini", "aero.ini", "car.ini", "engine.ini", "brakes.ini"
    };

    @Override
    public void run() throws Exception {
        String[] args = getScriptArgs();
        File out = new File(args.length > 0 ? args[0] : "C:\\re\\out");
        out.mkdirs();
        PrintWriter idx = new PrintWriter(new FileWriter(new File(out, "index.txt")));
        DecompInterface dec = new DecompInterface();
        dec.openProgram(currentProgram);
        Memory mem = currentProgram.getMemory();
        Set<Function> done = new HashSet<>();

        for (String key : KEYS) {
            for (int enc = 0; enc < 2; enc++) {
                byte[] pat = enc == 0 ? (key + "\0").getBytes(StandardCharsets.US_ASCII)
                                      : (key + "\0").getBytes(StandardCharsets.UTF_16LE);
                Address a = mem.getMinAddress();
                while (a != null) {
                    a = mem.findBytes(a, pat, null, true, monitor);
                    if (a == null) break;
                    for (Reference r : getReferencesTo(a)) {
                        Function f = getFunctionContaining(r.getFromAddress());
                        String fn = f == null ? "?" : f.getName() + "@" + f.getEntryPoint();
                        idx.printf("%s\t%s\tstr=%s\tref=%s\tfunc=%s%n", key, enc == 0 ? "ascii" : "utf16", a, r.getFromAddress(), fn);
                        if (f != null && done.add(f)) {
                            DecompileResults res = dec.decompileFunction(f, 120, monitor);
                            if (res.decompileCompleted()) {
                                try (PrintWriter w = new PrintWriter(new FileWriter(new File(out, f.getEntryPoint() + ".c")))) {
                                    w.println("// keys: " + key + "  func " + fn);
                                    w.println(res.getDecompiledFunction().getC());
                                }
                            }
                        }
                    }
                    a = a.add(1);
                }
            }
        }
        idx.close();
        println("DumpKeys done: " + done.size() + " functions");
    }
}
