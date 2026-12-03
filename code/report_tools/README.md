# Optional local report generation

Reports can be edited directly in `../../reports/portugues/main.tex` and `../../reports/english/main.tex`. Overleaf needs only the chosen report folder's main.tex and figures/.

These scripts regenerate report bodies from sections.json. Running build_reports.py overwrites direct edits in main.tex: first reconcile changes with sections.json or keep a backup. Run the scripts from code/, after installing any optional plotting dependencies. Generated figures go into the language-specific reports folders. Python scripts do not run inside Overleaf.
