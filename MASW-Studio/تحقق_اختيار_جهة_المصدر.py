"""Regression check for selecting the one-sided receiver subset of an interior shot."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import batch_processing as bp
from maswavespy.wavefield import RecordMC

class FakeTrace:
    def __init__(self, channel, receiver_x):
        self.data = np.full(128, float(channel + 1), dtype=float)
        self.stats = SimpleNamespace(
            sampling_rate=1000.0,
            seg2={"RECEIVER_LOCATION": str(receiver_x), "SOURCE_LOCATION": "6.2"},
        )

class FakeStream(list):
    pass

original_read = bp.read
try:
    bp.read = lambda path, format=None: FakeStream(FakeTrace(i, i) for i in range(8))
    item = bp._read_one(Path('synthetic-interior.seg2'))
finally:
    bp.read = original_read
assert item['direction'] == 'reverse'
assert item['n'] == 7
assert np.isclose(item['x1_m'], 0.2)
assert item['valid_channels'] == list(range(1, 8))
assert item['geometry_selection'] == 'interior source; used left side (7 receivers)'
record = RecordMC('test','interior',item['traces'],item['n'],item['direction'],item['dx_m'],item['x1_m'],1000,0)
view = record._direction_record()
assert view[0,0] == 7.0 and view[0,-1] == 1.0
print('interior-left subset and reverse orientation PASS')
