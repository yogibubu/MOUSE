MOUSE — avvio differito, precisione adattiva e consistenza termica
13 dicembre 2026

Calcoli: Apple M3 Ultra, 32 core, 512 GiB; macOS 27.0.1, build 26A434.
Nessun calcolo elettronico è eseguito sul portatile.

1. Le dodici routine di risposta NN prima importate dal calcolatore vengono
   caricate nei soli rami che le usano. I corpi matematici dei dodici metodi
   NN sono invariati (confronto AST). I 503 simboli del pacchetto e i dodici
   accessi espliciti preesistenti restano identici. La prova separata verifica
   che un calcolo GFN2 ordinario non carichi nn_xtb_parameters. Il guadagno
   di avvio osservato nel pilot è modesto; non si rivendica un grande speedup.
2. Il predittore controlla andamento del residuo e residui degli autovettori
   di frontiera, calcolati in FP64. L'indicatore spettrale guida la scelta
   della precisione e non sostituisce la convergenza SCF. Una previsione
   FP32 troppo incerta viene scartata prima di formare la densità SCC.
   Stagnazione e regione di precisione finale portano al passaggio a FP64,
   con azzeramento della storia. Restano massimo otto cicli FP32 e ripiego
   sull'avvio FP64 originale se la rifinitura non converge. Nessuna soglia
   finale viene allentata; i gradienti finali usano FP64.
3. Dieci geometrie preregistrate comprendono glicine di 227/451 atomi con
   perturbazioni cartesiane, piegatura e compressione, e tre polieni finiti
   C120H122. I due profili accuracy=1 e 1e-4 vengono confrontati con avvii
   FP64 indipendenti. Densità, occupazioni, cariche, energie e gradienti
   sono registrati. Il minimo gap misurato è circa 0.0047 hartree.
   Sei problemi generalizzati a spettro noto coprono condizionamenti fino
   a 1e10. La verifica indipendente usa tblite sulle due geometrie più
   sensibili e differenze finite sul poliene a piccolo gap.

I nuovi controlli hanno individuato una precedente scorciatoia termica:
SCF usava 0 K nel ramo a gap aperto, mentre le occupazioni finali erano
ricalcolate alla temperatura richiesta. Ora il ramo a gap aperto conserva
la temperatura richiesta. La fase ausiliaria a temperatura elevata, quando
usata, termina comunque alla temperatura richiesta. Questa correzione è
verificata separatamente a 0, 300 e 1000 K.

I precedenti test di ripiego contenevano un riferimento numerico acquisito
prima della correzione termica; ora il confronto di ripiego viene eseguito
con un avvio indipendente FP64 della stessa implementazione corretta.
I limiti del controllo non sono stati modificati.

I sorgenti delle prove precedenti restano identificati in stage9/stage10;
non sono attribuiti all'implementazione corrente. La versione adottata usa
questo overlay e i relativi SHA-256. Il C++ e il binario nativo restano
quelli qualificati dal commit 841532b; SHA-256 del binario:
43d34818dfcf7acc4e5ae7fdaf793c3d9043cd96d7d2b941016ac1423c5edf80.
source_provenance.json ricostruisce le stesse modifiche dai distinti baseline
di produzione e dell'overlay eseguito; non afferma identità dei file completi.
La campagna temporale rinnova i 144 record MOUSE e i dodici riferimenti
accoppiati della glicina; i restanti riferimenti mantengono la loro identità.

Campagna completata: 144 nuovi record MOUSE e dodici riferimenti tblite
rinnovati sulla glicina; restano 132 riferimenti già validi nel loro epoch.
