@echo off
rem Veille amont vLLM — lanceur du service planifie (siege po-2028:vllm).
rem Versionne ici pour la reproductibilite ; la tache planifiee pointe vers la copie
rem deployee hors depot : D:\vllm-data\bench\seat-po2028\veille\run_veille.cmd
rem (un instrument qui vit dans un worktree meurt avec lui).
rem Aucune cle ici : le script lit la sienne par regex dans v2_service.env.
setlocal
set PATH=C:\Program Files\GitHub CLI;%PATH%
cd /d D:\vllm-data\bench\seat-po2028\veille
"C:\Users\jsboi\AppData\Local\Programs\Python\Python313\python.exe" -I voltron_upstream_watch.py --max-items 20 >> run.log 2>&1
echo exit=%ERRORLEVEL% >> run.log
endlocal
