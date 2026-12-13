PASSED=0
FAILED=0
if [[ -n ${CE_TESTS_ONLY:-} ]]; then
    declare -A CE_ONLY=()
    while IFS= read -r _ce_name; do CE_ONLY[$_ce_name]=1; done < "$CE_TESTS_ONLY"
fi

check() {
    local name="$1" expected="$2" actual="$3"
    [[ -n ${CE_TESTS_ONLY:-} && -z ${CE_ONLY[$name]:-} ]] && return 0
    if [[ "$expected" == "$actual" ]]; then
        PASSED=$((PASSED + 1))
        [[ -n ${CE_TEST_REPORT:-} ]] && printf 'PASS\t%s\t%s\n' "$name" "${BASH_LINENO[0]}" >> "$CE_TEST_REPORT"
    else
        FAILED=$((FAILED + 1))
        [[ -n ${CE_TEST_REPORT:-} ]] && printf 'FAIL\t%s\t%s\n' "$name" "${BASH_LINENO[0]}" >> "$CE_TEST_REPORT"
        printf 'FAIL %s\n  expected: %q\n  actual:   %q\n' "$name" "$expected" "$actual"
    fi
    return 0
}

finish() {
    echo "$PASSED/$((PASSED + FAILED)) passed"
    [[ $FAILED -eq 0 ]]
}
