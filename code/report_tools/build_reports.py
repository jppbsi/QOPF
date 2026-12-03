"""Refresh report bodies from documented project-delivery content."""
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent
parts=json.loads((HERE/'sections.json').read_text())
for language in ['en','pt']:
    path=HERE.parents[1]/'reports'/({'pt':'portugues','en':'english'}[language])/'main.tex';text=path.read_text()
    start=text.index('\\section{');bib=text.index('\\begin{thebibliography}')
    body=''
    for i,part in enumerate(parts):
        content=part[language]
        import re
        content=re.sub(r'(\\includegraphics(?:\[[^]]*\])?\{)([^}]+)(\})',lambda m:m[1]+'figures/'+m[2]+m[3],content)
        body+='\\section{'+part[language+'_title']+'}\\label{sec:'+str(i+1)+'}\n'+content+'\n\\clearpage\n'
    path.write_text(text[:start]+body+text[bib:])
