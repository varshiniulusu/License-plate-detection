import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np
from src.database import delete, history, save
from src.preprocessing import enhance
from src.tracker import Tracker
from src.validator import normalize
from src.ui import decode
from src.ocr import best, Reading
from training.prepare import prepare


class RecognitionTests(unittest.TestCase):
    def test_common(self):
        for value in ("AP39AB1234","TS09CD5678","KA01MN4321","22BH1234AA"):
            self.assertEqual(normalize(value),(value,"matched"))

    def test_normalization(self):
        self.assertEqual(normalize("ap-39 ab I234"),("AP39AB1234","corrected"))
        self.assertEqual(normalize("ARMY 42"),("ARMY42","other format"))
        self.assertEqual(normalize(""),("","unreadable"))

    def test_confidence(self):
        raw = Reading("ARMY42","ARMY42","other format",.88,"original")
        weak = Reading("AP39AB1234","AP39AB1234","matched",.18,"enhanced")
        self.assertEqual(best([weak,raw],.4),raw)

    def test_fixtures(self):
        for path in Path("samples").glob("*.png"):
            image = decode(path.read_bytes())
            for view in enhance(image):
                self.assertEqual(view.ndim,2)
                self.assertEqual(view.dtype,np.uint8)
        with self.assertRaises(ValueError):
            decode(b"bad file")
        with self.assertRaises(ValueError):
            enhance(None)

    def test_tracks(self):
        t = Tracker()
        a,b = t.update([(0,0,50,50),(60,0,110,50)])
        self.assertEqual(t.update([(62,0,112,50),(2,0,52,50)]),[b,a])
        self.assertFalse(t.first_read(a,""))
        self.assertTrue(t.first_read(a,"AP39AB1234"))
        self.assertFalse(t.first_read(a,"AP39AB1234"))
        self.assertFalse(t.first_read(b,"AP39AB1234"))

    def test_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"store.db"
            self.assertEqual(history(path),[])
            self.assertFalse(path.exists())
            row = dict(number="AP39AB1234",raw="AP 39 AB 1234",detection=.8,ocr=.9,vehicle="car",frame_ms=100)
            save(path,[row,row],"image")
            rows = history(path)
            self.assertEqual(len(rows),2)
            delete(path,rows[0]["id"])
            self.assertEqual(history(path)[0]["raw"],row["raw"])
            delete(path)
            self.assertEqual(history(path),[])

    def test_group_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/"raw"
            for sub in ["images","labels"]:
                (source/sub).mkdir(parents=True)
            for i in range(10):
                image = np.full((20,20,3),i,np.uint8)
                cv2.imwrite(str(source/"images"/f"{i}.png"),image)
                (source/"labels"/f"{i}.txt").write_text("0 .5 .5 .2 .1")
            self.assertEqual(prepare(source, root/"prepared"),dict(train=7,val=2,test=1))

