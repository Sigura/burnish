/* Test helper for C and C++ tasks. Each TEST runs in a forked child, so a crash or a sanitizer error fails only that
   test. CE_TESTS_ONLY / CE_TEST_REPORT as in the other helpers. */
#ifndef TESTKIT_H
#define TESTKIT_H
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static int tk_passed, tk_failed, tk_cur_failed;
static const char *tk_cur_name;

static inline void tk_fail_head(int line) {
    if (!tk_cur_failed) printf("FAIL %s\n", tk_cur_name);
    tk_cur_failed = 1;
    printf("  test line %d: ", line);
}

#define EXPECT(cond) do { if (!(cond)) { tk_fail_head(__LINE__); printf("%s\n", #cond); fflush(stdout); } } while (0)
#define EXPECT_EQ_INT(want, got) do { long long tk_w = (long long)(want), tk_g = (long long)(got); \
    if (tk_w != tk_g) { tk_fail_head(__LINE__); printf("%s: expected %lld, got %lld\n", #got, tk_w, tk_g); \
    fflush(stdout); } } while (0)
/* a function, so that a temporary passed as `got` (a C++ string's c_str()) lives until the comparison is done */
static inline void tk_eq_str(const char *want, const char *got, int line, const char *expr) {
    if (!got || strcmp(want, got) != 0) {
        tk_fail_head(line);
        printf("%s: expected \"%s\", got \"%s\"\n", expr, want, got ? got : "(null)");
        fflush(stdout);
    }
}
#define EXPECT_EQ_STR(want, got) tk_eq_str((want), (got), __LINE__, #got)

static int tk_selected(const char *name) {
    const char *only = getenv("CE_TESTS_ONLY");
    if (!only || !*only) return 1;
    FILE *f = fopen(only, "r");
    if (!f) return 1;
    char line[512];
    int found = 0;
    while (fgets(line, sizeof line, f)) {
        line[strcspn(line, "\n")] = 0;
        if (strcmp(line, name) == 0) { found = 1; break; }
    }
    fclose(f);
    return found;
}

static void tk_run(const char *name, void (*fn)(void)) {
    if (!tk_selected(name)) return;
    fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) {
        alarm(2);
        tk_cur_failed = 0;
        tk_cur_name = name;
        fn();
        fflush(stdout);
        _exit(tk_cur_failed ? 1 : 0);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    int ok = WIFEXITED(status) && WEXITSTATUS(status) == 0;
    if (ok) tk_passed++;
    else {
        tk_failed++;
        if (WIFSIGNALED(status)) printf("FAIL %s: killed by signal %d%s\n", name, WTERMSIG(status),
                                        WTERMSIG(status) == SIGALRM ? " (timeout 2 s)" : "");
        else if (WEXITSTATUS(status) != 1) printf("FAIL %s: exit %d (sanitizer error, see above)\n", name,
                                                   WEXITSTATUS(status));
    }
    const char *rep = getenv("CE_TEST_REPORT");
    if (rep && *rep) {
        FILE *f = fopen(rep, "a");
        if (f) { fprintf(f, "%s\t%s\t0\n", ok ? "PASS" : "FAIL", name); fclose(f); }
    }
    fflush(stdout);
}

#define TEST(name, fn) tk_run(name, fn)

static int tk_finish(void) {
    printf("%d/%d passed\n", tk_passed, tk_passed + tk_failed);
    return tk_failed ? 1 : 0;
}
#endif
