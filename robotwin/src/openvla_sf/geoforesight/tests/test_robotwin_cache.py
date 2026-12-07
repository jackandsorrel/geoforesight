import json
import os
import tempfile
import unittest

import imageio
import numpy as np

from geoforesight.extract_rlds_vggt_cache import decode_image, finalize_index


class RoboTwinCacheTest(unittest.TestCase):
    def test_decode_image_passthrough_and_jpeg(self):
        image = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
        np.testing.assert_array_equal(decode_image(image), image)
        encoded = imageio.imwrite(imageio.RETURN_BYTES, image, format="png")
        np.testing.assert_array_equal(decode_image(encoded), image)

    def test_finalize_index(self):
        with tempfile.TemporaryDirectory(dir=os.getcwd()) as tmp:
            index = {"robotwin_beat_block_hammer__traj_0000": {}, "robotwin_beat_block_hammer__traj_0001": {}}
            with open(os.path.join(tmp, "index.json"), "w") as f:
                json.dump(index, f)
            finalize_index(tmp)
            with open(os.path.join(tmp, "rlds_index.json")) as f:
                out = json.load(f)
            self.assertEqual(out["train"], list(index))

    def test_finalize_rejects_noncontiguous_index(self):
        with tempfile.TemporaryDirectory(dir=os.getcwd()) as tmp:
            with open(os.path.join(tmp, "index.json"), "w") as f:
                json.dump({"robotwin_beat_block_hammer__traj_0002": {}}, f)
            with self.assertRaises(RuntimeError):
                finalize_index(tmp)


if __name__ == "__main__":
    unittest.main()
