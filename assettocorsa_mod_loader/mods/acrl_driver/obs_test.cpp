// Verification tool: obs_test.exe <acrl_actor.bin> <in.bin> <out.bin>
// in.bin  : records of { CaiCarData (672 B), double spline_pos, float prev[3] }
// out.bin : records of { float obs[43], float act[3] }
// Compared against Python by vulkan-game/tools/verify_cmod_obs.py.
#include "acrl_policy.h"

int wmain(int argc, wchar_t** argv) {
    if (argc < 4) { fprintf(stderr, "usage: obs_test model.bin in.bin out.bin\n"); return 2; }
    acrl::Policy p; std::string err;
    if (!p.Load(argv[1], err)) { fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
    FILE* fi = _wfopen(argv[2], L"rb"); FILE* fo = _wfopen(argv[3], L"wb");
    if (!fi || !fo) return 1;
    CaiCarData c; double spl; float prev[3], obs[acrl::kObsDim], act[acrl::kActDim];
    int n = 0;
    while (fread(&c, sizeof c, 1, fi) == 1 && fread(&spl, 8, 1, fi) == 1 && fread(prev, 4, 3, fi) == 3) {
        p.Obs(c, spl, prev, obs); p.Act(obs, act);
        fwrite(obs, 4, acrl::kObsDim, fo); fwrite(act, 4, acrl::kActDim, fo); n++;
    }
    fclose(fi); fclose(fo);
    printf("%d records\n", n);
    return 0;
}
