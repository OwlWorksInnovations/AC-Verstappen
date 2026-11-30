// Pass 2: decompile functions by address, their callers (2 levels), and code near given strings.
// args: outdir addr1 addr2 ... ; strings: str:<text>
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

public class Trace2 extends GhidraScript {
    DecompInterface dec;
    File out;
    Set<Function> done = new HashSet<>();
    PrintWriter idx;

    void dump(Function f, String why) throws Exception {
        if (f == null || !done.add(f)) return;
        DecompileResults r = dec.decompileFunction(f, 180, monitor);
        idx.printf("%s\t%s\t%s%n", f.getEntryPoint(), f.getName(), why);
        if (!r.decompileCompleted()) return;
        try (PrintWriter w = new PrintWriter(new FileWriter(new File(out, f.getEntryPoint() + ".c")))) {
            w.println("// " + why);
            w.println(r.getDecompiledFunction().getC());
        }
    }

    void callers(Function f, int depth, String why) throws Exception {
        if (f == null || depth == 0) return;
        for (Function c : f.getCallingFunctions(monitor)) {
            dump(c, "caller of " + f.getEntryPoint() + " (" + why + ")");
            callers(c, depth - 1, why);
        }
    }

    @Override
    public void run() throws Exception {
        String[] a = getScriptArgs();
        out = new File(a[0]); out.mkdirs();
        idx = new PrintWriter(new FileWriter(new File(out, "index2.txt")));
        dec = new DecompInterface(); dec.openProgram(currentProgram);
        Memory mem = currentProgram.getMemory();
        for (int i = 1; i < a.length; i++) {
            String s = a[i];
            if (s.startsWith("strs:")) {  // defined strings matching a regex -> list + dump referencing functions
                java.util.regex.Pattern rx = java.util.regex.Pattern.compile(s.substring(5));
                try (PrintWriter w = new PrintWriter(new FileWriter(new File(out, "strings_" + i + ".txt")))) {
                    for (Data d : currentProgram.getListing().getDefinedData(true)) {
                        Object v = d.getValue();
                        if (!(v instanceof String) || !rx.matcher((String) v).find()) continue;
                        StringBuilder refs = new StringBuilder();
                        for (Reference r : getReferencesTo(d.getAddress())) {
                            Function f = getFunctionContaining(r.getFromAddress());
                            refs.append(" ").append(f == null ? r.getFromAddress().toString() : f.getEntryPoint().toString());
                            if (f != null) dump(f, "refs string \"" + v + "\"");
                        }
                        w.println(d.getAddress() + "\t\"" + v + "\"\t" + refs);
                    }
                }
            } else if (s.equals("rtti")) {  // list every vftable symbol
                try (PrintWriter w = new PrintWriter(new FileWriter(new File(out, "vftables.txt")))) {
                    SymbolIterator it = currentProgram.getSymbolTable().getAllSymbols(true);
                    while (it.hasNext()) { Symbol sym = it.next(); String n = sym.getName(true); if (n.endsWith("::vftable")) w.println(sym.getAddress() + "\t" + n); }
                }
            } else if (s.startsWith("vtall:")) {  // vtall:<exact class>::vftable:<count> -> dump entries only
                String[] q = s.substring(6).split("@");
                String t = q[0]; int cnt = q.length > 1 ? Integer.parseInt(q[1]) : 40;
                SymbolIterator it = currentProgram.getSymbolTable().getAllSymbols(true);
                while (it.hasNext()) {
                    Symbol sym = it.next();
                    if (!sym.getName(true).equals(t)) continue;
                    for (int e = 0; e < cnt; e++) {
                        long ptr = mem.getLong(sym.getAddress().add(e * 8));
                        Function f = getFunctionAt(toAddr(ptr));
                        if (f == null) break;
                        idx.printf("%s[%d] = %s%n", t, e, f.getEntryPoint());
                        dump(f, t + " entry " + e);
                    }
                }
            } else if (s.startsWith("vt:")) {  // vftable whose symbol name contains text: dump entries + their callees
                String t = s.substring(3);
                SymbolIterator it = currentProgram.getSymbolTable().getAllSymbols(true);
                while (it.hasNext()) {
                    Symbol sym = it.next();
                    String full = sym.getName(true);
                    if (!full.contains(t) || !full.contains("vftable")) continue;
                    idx.printf("vftable %s at %s%n", full, sym.getAddress());
                    for (int e = 0; e < 6; e++) {
                        long ptr = mem.getLong(sym.getAddress().add(e * 8));
                        Function f = getFunctionAt(toAddr(ptr));
                        if (f == null) continue;
                        dump(f, "vt entry " + e + " of " + t);
                        for (Function c : f.getCalledFunctions(monitor)) {
                            dump(c, "callee of vt entry " + e);
                            for (Function c2 : c.getCalledFunctions(monitor)) if (c2.getBody().getNumAddresses() > 400) dump(c2, "callee2 of vt entry " + e);
                        }
                    }
                }
            } else if (s.startsWith("str:")) {
                String t = s.substring(4);
                for (int enc = 0; enc < 2; enc++) {
                    byte[] pat = enc == 0 ? t.getBytes(StandardCharsets.US_ASCII) : t.getBytes(StandardCharsets.UTF_16LE);
                    Address p = mem.getMinAddress();
                    while ((p = mem.findBytes(p, pat, null, true, monitor)) != null) {
                        // strings may be referenced from their start a few bytes earlier
                        for (int back = 0; back <= 16; back += (enc == 0 ? 1 : 2)) {
                            for (Reference r : getReferencesTo(p.subtract(back))) {
                                Function f = getFunctionContaining(r.getFromAddress());
                                dump(f, "refs string " + t);
                                callers(f, 1, t);
                            }
                        }
                        p = p.add(1);
                    }
                }
            } else {
                boolean withCallers = s.startsWith("c:");
                Address ad = toAddr(withCallers ? s.substring(2) : s);
                Function f = getFunctionAt(ad);
                if (f == null) f = getFunctionContaining(ad);
                dump(f, "requested " + s);
                if (withCallers) callers(f, 2, s);
            }
        }
        idx.close();
        println("Trace2 done: " + done.size());
    }
}
