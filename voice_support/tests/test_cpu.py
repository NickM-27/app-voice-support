from voice.cpu import X86_64_V2_FLAGS, missing_x86_64_v2

V1_FLAGS = (
    "fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36"
    " clflush mmx fxsr sse sse2 syscall nx lm"
)
V2_FLAGS = V1_FLAGS + " pni ssse3 cx16 sse4_1 sse4_2 popcnt lahf_lm hypervisor"


def cpuinfo(flags: str) -> str:
    return (
        "processor\t: 0\n"
        "model name\t: Common KVM processor\n"
        f"flags\t\t: {flags}\n"
        "\n"
        "processor\t: 1\n"
        f"flags\t\t: {flags}\n"
    )


def test_kvm64_lacks_x86_64_v2():
    assert missing_x86_64_v2(cpuinfo(V1_FLAGS), "x86_64") == [
        "pni",
        "ssse3",
        "sse4_1",
        "sse4_2",
        "popcnt",
        "cx16",
        "lahf_lm",
    ]


def test_a_v2_cpu_lacks_nothing():
    assert missing_x86_64_v2(cpuinfo(V2_FLAGS), "x86_64") == []


def test_other_architectures_are_not_checked():
    assert missing_x86_64_v2(cpuinfo(V1_FLAGS), "aarch64") == []


def test_no_flags_line_says_nothing():
    assert missing_x86_64_v2("processor\t: 0\n", "x86_64") == []


def test_flag_names_are_whole_words():
    # "sse4_2" must not count as "sse", nor the other way round.
    assert "sse" in missing_x86_64_v2(cpuinfo("sse2 sse4_2"), "x86_64")
    assert len(set(X86_64_V2_FLAGS)) == len(X86_64_V2_FLAGS)
