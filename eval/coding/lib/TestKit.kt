var passed = 0
var failed = 0
val ceOnly: Set<String>? = System.getenv("CE_TESTS_ONLY")?.takeIf { it.isNotEmpty() }?.let { java.io.File(it).readLines().toSet() }
val ceReport: java.io.File? = System.getenv("CE_TEST_REPORT")?.takeIf { it.isNotEmpty() }?.let { java.io.File(it) }

fun check(name: String, block: () -> Unit) {
    if (ceOnly != null && name !in ceOnly) return
    try {
        block()
        passed++
        ceReport?.appendText("PASS\t$name\t0\n")
    } catch (e: Throwable) {
        failed++
        ceReport?.appendText("FAIL\t$name\t0\n")
        println("FAIL $name: $e")
    }
}

fun eq(expected: Any?, actual: Any?) {
    if (expected != actual) throw AssertionError("expected <$expected> but was <$actual>")
}

inline fun <reified T : Throwable> throws(block: () -> Unit) {
    try {
        block()
    } catch (e: Throwable) {
        if (e is T) return
        throw AssertionError("expected ${T::class.simpleName} but got $e")
    }
    throw AssertionError("expected ${T::class.simpleName}")
}

fun finish() {
    println("$passed/${passed + failed} passed")
    kotlin.system.exitProcess(if (failed == 0) 0 else 1)
}
