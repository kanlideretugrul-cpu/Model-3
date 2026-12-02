import unittest
from datetime import date
from building_rules import category, exterior, interior, aggregate

def row(code,grade,typ="Kolon",floor="Z"):
    return dict(floor=floor,element_code=code,element_type=typ,confirmed_grade=grade)

class Rules(unittest.TestCase):
    def test_category(self):
        self.assertEqual(category(599,10,"Betonarme",False),"KATEGORI_1")
        self.assertEqual(category(600,10,"Betonarme",False),"SINIR_INCELEME")
        self.assertEqual(category(599,11,"Betonarme",False),"KATEGORI_2")
        self.assertEqual(category(599,None,"Betonarme",False),"EKSIK")
    def test_exterior(self):
        def ext(**kw):
            return exterior(**dict(dict(full=False,partial=False,drift=0,rotation=0,settlement=0,blocked=False,unsafe=False),**kw))
        for kwargs,expected in [({"full":True},"Yıkık"),({"partial":True},"Acil yıktırılacak"),({"drift":.031},"Acil yıktırılacak"),({"drift":.03},"Ağır hasarlı"),({"rotation":3.1},"Acil yıktırılacak"),({"rotation":3},"Ağır hasarlı"),({"settlement":.34},"Ağır hasarlı"),({"blocked":True},"Ağır hasarlı")]:
            self.assertEqual(ext(**kwargs)["grade"],expected)
        self.assertTrue(ext(drift=.01,rotation=1,settlement=1/3)["interior"])
        self.assertFalse(ext(unsafe=True).get("interior",False))
        self.assertFalse(ext(drift=None).get("interior",False))
    def test_interior(self):
        def check(rows,nonstructural=False,permit=date(2005,1,1),law=False,complete=True):
            return interior(rows,"Z",complete,nonstructural,permit,law)
        self.assertEqual(check([row("S1","O")])["grade"],"Hasarsız")
        self.assertEqual(check([row("S1","O")],True)["grade"],"Az hasarlı")
        self.assertEqual(check([row("S1","B")])["grade"],"Az hasarlı")
        self.assertEqual(check([row("S1","C")])["grade"],"Orta hasarlı")
        self.assertEqual(check([row("S1","O"),row("K1","D","Kiriş")])["grade"],"Orta hasarlı")
        self.assertEqual(check([row("S1","O"),row("M1","D","Merdiven")])["grade"],"Orta hasarlı")
        self.assertEqual(check([row("S1","C"),row("S2","C")])["grade"],"Ağır hasarlı")
        self.assertEqual(check([row("S1","D")])["grade"],"Ağır hasarlı")
        self.assertEqual(check([row("S1","D")],permit=date(2015,1,1),law=True)["redirect"],"KATEGORI_2")
        self.assertIsNone(check([row("S1","D")],complete=False)["grade"])
        self.assertEqual(check([row("S1","C"),row("s1","C")])["grade"],"Orta hasarlı")

if __name__=="__main__":
    unittest.main()
