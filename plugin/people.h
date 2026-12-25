// People inside the rooms one can walk into. The game has no navigation there and puts nobody in by itself, so this creates them near the
// player and removes them again. Lines of rw2gta.txt: "person X Y Z HEADING STAFF MODEL ACTION", made by rw2gta/people.py.
// Z is the floor, or the seat for the actions that sit (PROP_HUMAN_SEAT_...). ACTION is a scenario of the game, or "DICTIONARY/ANIMATION".
// An action or a model that the game does not know does no harm: the person just stands there, or does not appear.
namespace people {

struct Person {
    float at[4];
    const char *model, *action, *clip;                              // clip: animation of the dictionary `action`, or 0 for a scenario
    unsigned hash;
    bool staff, bad, greeted, scared;
    int ped;
};
static const int MOST = 3000, ACTIVE = 16;
static const float APPEAR = 45, VANISH = 60;
static Person all[MOST];
static int count = 0;

static unsigned hash_of(const char* s) {                            // the hash of the game for names, "joaat"
    unsigned h = 0;
    for (; *s; s++) {
        h += (unsigned char)(*s >= 'A' && *s <= 'Z' ? *s + 32 : *s);
        h += h << 10; h ^= h >> 6;
    }
    h += h << 3; h ^= h >> 11;
    return h + (h << 15);
}

static char* word(char* p) {                                        // ends the word at p, returns the next one
    while (*p && *p != ' ') p++;
    if (*p) *p++ = 0;
    return p;
}

static void add(char* line) {                                       // what follows "person "
    if (count >= MOST) return;
    Person& q = all[count];
    float v[5];
    char* p = numbers(line, v, 5);
    while (*p == ' ') p++;
    for (int i = 0; i < 4; i++) q.at[i] = v[i];
    q.staff = v[4] > 0.5f;
    q.model = p; p = word(p);
    q.action = p; word(p);
    q.clip = 0;
    for (char* s = p; *s; s++) if (*s == '/') { *s = 0; q.clip = s + 1; break; }
    q.hash = hash_of(q.model);
    if (*q.model) count++;
}

static bool yes(u64* result) { return *result & 1; }

static void remove(Person& q) {
    int ped = q.ped;
    if (yes(call(0x7239B21A38F536BA, ped))) call(0x9614299DCB53E54B, (u64)&ped);               // DOES_ENTITY_EXIST, DELETE_PED
    q.ped = 0;
    q.greeted = q.scared = false;
}

static void act(Person& q) {
    if (q.clip) {
        call(0xEA47FE3719165B94, q.ped, q.action, q.clip, 4.0f, -4.0f, -1, 49, 0.0f, 0, 0, 0);      // TASK_PLAY_ANIM: again and again, upper body only
        call(0xF66A602F829E2A06, q.action);                                                   // REMOVE_ANIM_DICT
    } else if (starts(q.action, "PROP_HUMAN_SEAT")) {
        call(0xFA4EFC79F69D4F07, q.ped, q.action, q.at[0], q.at[1], q.at[2], q.at[3], -1, 0, 1);     // TASK_START_SCENARIO_AT_POSITION
    } else {
        call(0x142A02425FF02BD9, q.ped, q.action, -1, 0);                                     // TASK_START_SCENARIO_IN_PLACE
    }
}

// Tries to bring in one person. What it needs is loaded over the next calls, so nothing ever waits.
static bool appear(Person& q) {
    if (!yes(call(0x35B9E0803292B641, (u64)q.hash))) { q.bad = true; return false; }           // IS_MODEL_IN_CDIMAGE
    float z[2] = {0, 0};
    if (!yes(call(0xC906A7DAB05C8D2B, q.at[0], q.at[1], q.at[2] + 0.9f, (u64)z, 0, 0))) return false;       // GET_GROUND_Z: is the room there yet?
    if (z[0] < q.at[2] - 1.2f) return false;
    bool there = yes(call(0x98A4EB5D89A0C952, (u64)q.hash));                                  // HAS_MODEL_LOADED
    if (!there) call(0x963D27A58DF860AC, (u64)q.hash);                                        // REQUEST_MODEL
    if (q.clip) {
        if (!yes(call(0x2DA49C3B79856961, q.action))) { q.clip = 0; q.action = "WORLD_HUMAN_STAND_IMPATIENT"; }          // DOES_ANIM_DICT_EXIST
        else if (!yes(call(0xD031A9162D01088C, q.action))) { call(0xD3BD40951412FEF6, q.action); there = false; }        // HAS_, REQUEST_ANIM_DICT
    }
    if (!there) return false;
    q.ped = (int)*call(0xD49F9B0955C367DE, 26, (u64)q.hash, q.at[0], q.at[1], q.at[2], q.at[3], 0, 0);      // CREATE_PED
    call(0xE532F5D78798DAAB, (u64)q.hash);                                                    // SET_MODEL_AS_NO_LONGER_NEEDED
    if (!q.ped) return false;
    call(0xC8A9481A01E63C28, q.ped, 0);                                                       // SET_PED_RANDOM_COMPONENT_VARIATION
    call(0x8E2530AA8ADA980E, q.ped, q.at[3]);                                                 // SET_ENTITY_HEADING
    call(0x9F8AA94D6D97DBF4, q.ped, 1);                                                       // SET_BLOCKING_OF_NON_TEMPORARY_EVENTS: they stay where they are
    call(0x971D38760FBC02EF, q.ped, 1);                                                       // SET_PED_KEEP_TASK
    act(q);
    return true;
}

// Called every frame.
static void update() {
    static int frame = 0, shots = 0;
    if (!count) return;
    u64 me = *call(0xD80958FC74E988A6);                                                       // PLAYER_PED_ID
    if (yes(call(0x34616828CD07F1A1, me))) shots = 30;                                        // IS_PED_SHOOTING, for one frame only
    if (shots) shots--;
    if (++frame % 10) return;
    u64* c = call(0x3FEF770D40960D5A, me, 1);                                                 // GET_ENTITY_COORDS
    float at[3] = {real(c[0]), real(c[1]), real(c[2])};
    int active = 0, next = -1, furthest = -1;
    float best = APPEAR, worst = 0;
    for (int i = 0; i < count; i++) {
        Person& q = all[i];
        float d = route::gap(at, q.at), up = q.at[2] - at[2];
        if (!q.ped) {
            if (!q.bad && d < best && up < 15 && up > -15) { best = d; next = i; }
            continue;
        }
        if (d > VANISH) { remove(q); continue; }
        active++;
        if (d > worst) { worst = d; furthest = i; }
        if (yes(call(0x5F9532F3B5CC2551, q.ped, 0))) continue;                                // IS_ENTITY_DEAD
        if (shots && d < 25 && !q.scared) {
            q.scared = true;
            call(0x3EB1FE9E8E908E15, q.ped, -1);                                              // TASK_COWER
        } else if (q.staff && !q.greeted && !q.scared && d < 3.2f && up < 1.5f && up > -2) {
            q.greeted = true;
            call(0x69F4BE8C8CC4796C, q.ped, me, 5000, 2048, 3);                               // TASK_LOOK_AT_ENTITY
            call(0x8E04FEDD28D42462, q.ped, "GENERIC_HI", "SPEECH_PARAMS_FORCE", 0);          // PLAY_PED_AMBIENT_SPEECH_NATIVE
        }
    }
    if (next < 0) return;
    if (active >= ACTIVE) {                                                                   // the nearest ones count
        if (worst < best + 8) return;
        remove(all[furthest]);
    }
    appear(all[next]);
}

}  // namespace people
