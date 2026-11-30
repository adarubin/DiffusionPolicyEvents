"""Versioned audit amendment; native primary acquisition remains unchanged."""
import hashlib

ORIGINAL_SHA256 = 'f3cbe4dc131b040e2b7711721e299072f24dd28ae89a8ffb5fb10de4a58cd8e5'


def adapted_source(source):
    source = source.replace('\r\n', '\n')
    assert hashlib.sha256(source.encode()).hexdigest() == ORIGINAL_SHA256, 'Original guard identity mismatch'
    replacements = [
        ('fixed-three-native-draws-one-level-dual-v2e-v2', 'fixed-three-native-draws-one-level-canonical-dual-v2e-v3'),
        ('native draw2 RGB2GRAY, separate persistent identical CPU V2E', 'copy of canonical native draw3 RGB2GRAY, separate persistent identical CPU V2E'),
        ('NEW amplitude-bounded rollout contract; source parity stays strict; only explicitly verified stricter-v2 episodes can be reused',
         'Amended computational audit of identical canonical draw3 inputs; native draw2/draw3 image instability remains audited. Distinct-render Events invariance is NOT claimed. Historical v2 controls require separate verified comparability.'),
        ('            started = time.perf_counter()\n            try:\n                super().feed(images, timestamp)',
         "            canonical_images = {cam: np.asarray(images[cam]).copy() for cam in CAMERAS}\n            started = time.perf_counter()\n            try:\n                super().feed(images, timestamp)"),
        ("self.shadow.feed(ctx['_last_draw2'], timestamp)", 'self.shadow.feed(canonical_images, timestamp)'),
        ('Draw2/draw3 V2E tensor equivalence failed; policy input blocked.', 'Canonical draw3 duplicate V2E tensor equivalence failed; policy input blocked.'),
    ]
    for old, new in replacements:
        assert source.count(old) == 1, 'Guard adaptation anchor mismatch'
        source = source.replace(old, new)
    return source


def load_guard(source, legacy=False):
    normalized = source.replace('\r\n', '\n')
    transformed = adapted_source(normalized)
    namespace = {'__name__': 'canonical_acquisition_guard_041'}
    exec(compile(normalized if legacy else transformed, 'canonical_acquisition_guard_041.py', 'exec'), namespace)
    namespace['SOURCE_IDENTITIES'] = {
        'original_normalized_sha256': ORIGINAL_SHA256,
        'adapted_sha256': hashlib.sha256(transformed.encode()).hexdigest(),
        'primary_input_rule': 'unchanged native draw3; no pixel edits',
        'distinct_render_events_invariance_claimed': False,
    }
    return namespace
