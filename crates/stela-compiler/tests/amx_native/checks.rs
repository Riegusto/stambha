//! The harness itself: it passes the real paths and fails each fault a
//! stand-in for them injects, and a host without a covered tier fails
//! unless the tier is named optional.
use crate::harness::{
    Case, Form, Paths, Run, differential, fill, native, paths_for, paths_for_in, paths_on,
    set_mxcsr,
};
use std::panic::{AssertUnwindSafe, catch_unwind};
use stela_compiler::{
    TargetCpu,
    amx::{AmxOperation, AmxRegisters, Generation, native::Tier},
};

/// A small case every non-model path completes in full: vector fma32 with
/// bits 29:27 and the widening bits clear. With it the harness must pass
/// the real paths and catch each fault a stand-in injects.
const PROBE: Case = Case {
    name: "probe",
    seed: 0x2545_f491_4f6c_dd1d,
    operations: &[AmxOperation::Fma32],
    generations: &[Generation::M2],
    iterations: 64,
    fill,
    operand: |random| random.next() & !(7 << 27 | 3 << 60) | 1 << 63,
    runs_on: |paths| paths.tier() != Tier::Model,
    may_refuse: |_, _, _, _| false,
    forms: &[Form {
        name: "vector fma32",
        of: |_, _| true,
        floor: |_| 64,
    }],
};

/// [`PROBE`] admitting every refusal, so that only its floor can catch one.
const PERMISSIVE: Case = Case {
    may_refuse: |_, _, _, _| true,
    ..PROBE
};

#[test]
fn harness_passes_the_real_paths() {
    differential(&PROBE, &native);
    differential(&PERMISSIVE, &native);
}

/// The real path, then one Z bit flipped.
fn wrong_lane(
    paths: &Paths,
    generation: Generation,
    registers: &mut AmxRegisters,
    operation: AmxOperation,
    operand: u64,
) -> bool {
    let covered = native(paths, generation, registers, operation, operand);
    registers.z[0][0] ^= 1;
    covered
}

/// The real path, then MXCSR left at the AMX environment.
fn leaves_its_mxcsr(
    paths: &Paths,
    generation: Generation,
    registers: &mut AmxRegisters,
    operation: AmxOperation,
    operand: u64,
) -> bool {
    let covered = native(paths, generation, registers, operation, operand);
    set_mxcsr(0x1f80);
    covered
}

/// [`differential`] on `case` through the faulty `run` must fail with
/// `expected`. Where every path `case` runs on was left out, there is no
/// path to inject the fault into: the note is the test's whole result, as
/// for the cases themselves.
fn fails_with(case: &Case, run: &Run, expected: &str) {
    if paths_for(case.name, &case.runs_on).is_none() {
        return;
    }
    let error = catch_unwind(AssertUnwindSafe(|| differential(case, run)))
        .expect_err("the harness passed a faulty path");
    let message = error
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| error.downcast_ref::<&str>().copied())
        .unwrap_or_default();
    assert!(
        message.contains(expected),
        "the harness failed with {message:?}, not {expected:?}"
    );
}

#[test]
fn harness_catches_a_wrong_lane() {
    fails_with(&PROBE, &wrong_lane, "native differs from the model");
}

#[test]
fn harness_catches_a_path_that_leaves_its_mxcsr() {
    fails_with(&PROBE, &leaves_its_mxcsr, "came back as 0x1f80");
}

#[test]
fn harness_catches_a_refusal_that_changes_the_registers() {
    fails_with(
        &PERMISSIVE,
        &|_, _, registers, _, _| {
            registers.y[7][63] ^= 0x80;
            false
        },
        "a refused operand changed the registers",
    );
}

#[test]
fn harness_catches_a_refusal_it_does_not_admit() {
    fails_with(&PROBE, &|_, _, _, _, _| false, "which it covers");
}

#[test]
fn harness_catches_a_silent_refusal_by_its_floor() {
    fails_with(&PERMISSIVE, &|_, _, _, _, _| false, "under its floor of 64");
}

/// A host without a covered tier fails the tests unless the tier is
/// named optional, which leaves its paths out with a note.
#[test]
fn a_lacking_tier_fails_unless_named_optional() {
    let fma_host = TargetCpu::X86_64_V3;
    let error = paths_on(fma_host, "").unwrap_err();
    assert!(error.contains("lacks avx512f"), "{error}");
    let (paths, left_out) = paths_on(fma_host, "avx512f").unwrap();
    assert_eq!(paths.len(), 4);
    assert_eq!(left_out.len(), 2, "{left_out:?}");
    assert!(paths.iter().all(|paths| paths.tier() != Tier::Avx512));
    let error = paths_on(TargetCpu::X86_64_V2, "avx512f,f16c").unwrap_err();
    assert!(error.contains("lacks fma"), "{error}");
    let (paths, left_out) = paths_on(TargetCpu::X86_64_V2, " fma , avx512f,f16c").unwrap();
    assert_eq!((paths.len(), left_out.len()), (1, 5));
    assert!(
        paths_on(fma_host, "avx512bw")
            .unwrap_err()
            .contains("avx512bw")
    );
    let (paths, left_out) = paths_on(TargetCpu::X86_64_V4, "").unwrap();
    assert_eq!((paths.len(), left_out.len()), (6, 0));
}

/// A test that needs some of the paths skips only where every path it
/// needs was left out for lacking its tier's own feature: never on a host
/// with every feature, never for a filter that admits no path, and never
/// for a path left out for F16C alone (the cases that need F16C fail with
/// no F16C path, as main.rs says).
#[test]
fn paths_for_skips_only_where_the_tier_was_left_out() {
    let paths_for = |host, optional: &str, wanted: &dyn Fn(&Paths) -> bool| {
        let (paths, left_out) = paths_on(host, optional).unwrap();
        paths_for_in(&paths, &left_out, wanted)
    };
    let avx512 = |paths: &Paths| paths.tier() == Tier::Avx512;
    let avx512_f16c = |paths: &Paths| paths.tier() == Tier::Avx512 && paths.f16c;
    let multiply_add = |paths: &Paths| paths.tier() != Tier::Model;
    let any_f16c = |paths: &Paths| paths.f16c;
    let nothing = |_: &Paths| false;

    // Every feature: every filter that admits a path gets it, none skips.
    for wanted in [
        &avx512 as &dyn Fn(&Paths) -> bool,
        &avx512_f16c,
        &multiply_add,
        &any_f16c,
    ] {
        let paths = paths_for(TargetCpu::X86_64_V4, "", wanted)
            .unwrap()
            .unwrap();
        assert!(!paths.is_empty() && paths.iter().all(wanted));
    }

    // FMA3 and F16C, AVX-512F left out: the AVX-512F tests skip, the
    // multiply-add ones keep the two FMA paths.
    let fma_host = TargetCpu::X86_64_V3;
    assert!(paths_for(fma_host, "avx512f", &avx512).unwrap().is_none());
    assert!(
        paths_for(fma_host, "avx512f", &avx512_f16c)
            .unwrap()
            .is_none()
    );
    let paths = paths_for(fma_host, "avx512f", &multiply_add)
        .unwrap()
        .unwrap();
    assert_eq!(paths.len(), 2);
    assert!(paths.iter().all(|paths| paths.tier() == Tier::Fma));

    // A filter that admits none of the six paths is wrong, not skipped.
    for host in [TargetCpu::X86_64_V4, fma_host] {
        let error = paths_for(host, "avx512f", &nothing).unwrap_err();
        assert!(error.contains("admits no path"), "{error}");
    }

    // No FMA3 or F16C, every feature left out: the tier tests skip, but a
    // test that needs F16C on the model tier fails.
    let v2 = TargetCpu::X86_64_V2;
    assert!(
        paths_for(v2, "fma,avx512f,f16c", &avx512)
            .unwrap()
            .is_none()
    );
    assert!(
        paths_for(v2, "fma,avx512f,f16c", &multiply_add)
            .unwrap()
            .is_none()
    );
    let error = paths_for(v2, "fma,avx512f,f16c", &any_f16c).unwrap_err();
    assert!(error.contains("lacks f16c"), "{error}");
    // A path that lacks its tier and F16C both is left out for its tier:
    // with F16C it still could not run.
    assert!(
        paths_for(v2, "fma,avx512f,f16c", &avx512_f16c)
            .unwrap()
            .is_none()
    );

    // Every tier but no F16C (a synthetic host: real FMA3 and AVX-512F
    // CPUs have F16C): a test that needs an F16C path of a tier the host
    // has fails, whatever the tier.
    let no_f16c = TargetCpu::X86_64_V2.with_fma().with_avx512f();
    for wanted in [&avx512_f16c as &dyn Fn(&Paths) -> bool, &any_f16c] {
        let error = paths_for(no_f16c, "f16c", wanted).unwrap_err();
        assert!(error.contains("lacks f16c"), "{error}");
    }
    assert!(paths_for(no_f16c, "f16c", &avx512).unwrap().is_some());
}
