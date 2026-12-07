import json,re
from pathlib import Path
from agrivision_m1.config import settings
STOP={"the","and","for","with","from","this","that","are","you","your","how","what","can","has","have","into","about","plant","crop","leaf","leaves","symptom","symptoms"}
def tokens(value:str)->set[str]:
 return {w for w in re.findall(r"[a-zA-Z][a-zA-Z-]{1,}|[\\u0900-\\u097f]+",value.casefold()) if len(w)>2 and w not in STOP}
class KnowledgeSearch:
 def __init__(self,path:str|None=None): self.path=Path(path or settings.knowledge_file)
 def search(self,query:str,crop:str|None=None,limit:int=4)->list[dict]:
  try: rows=json.loads(self.path.read_text(encoding="utf-8-sig"))
  except (OSError,json.JSONDecodeError): return []
  q=tokens(query); ranked=[]
  for row in rows if isinstance(rows,list) else []:
   if not isinstance(row,dict): continue
   aliases=[str(x) for x in row.get("c",[])]
   if crop and aliases and not any(crop.casefold() in a.casefold() or a.casefold() in crop.casefold() or a.casefold()=="any" for a in aliases): continue
   hay=" ".join([str(row.get("n","")),*[str(x) for x in row.get("k",[])],*aliases])
   score=len(q & tokens(hay))
   if score: ranked.append((score,row))
  ranked.sort(key=lambda x:x[0],reverse=True)
  return [{"title":r.get("n","Knowledge note"),"crop_aliases":r.get("c",[]),"keywords":r.get("k",[]),"cause":r.get("cause"),"treatment":r.get("cure",[]),"prevention":r.get("prev",[]),"quality":r.get("q",[]),"source":r.get("source") or "AgriVision local knowledge library; original source metadata not recorded","match_score":s} for s,r in ranked[:limit]]
