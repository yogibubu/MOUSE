MOUSE — predittore SCC su CPU con certificazione FP64, 13 dicembre 2026

Ambiente: Apple M3 Ultra, 32 core (24 performance + 8 efficiency), 512 GiB;
macOS 27.0.1, build 26A434. Calcoli e benchmark eseguiti solo sul sistema di
calcolo autorizzato; nessun calcolo elettronico sul portatile.

Il codice conserva la cache CAMM e il commutatore del commit 841532b.
DenseSCCPredictor gestisce al massimo otto diagonalizzazioni iniziali FP32,
poi disattiva il predittore e azzera la storia Pulay/Anderson. Il resto di SCC
usa il solutore FP64 originale. Un risultato FP32 non può superare il ramo
di convergenza né essere usato come soluzione finale. Dopo al massimo 24
cicli complessivi, una rifinitura non convergente provoca un nuovo avvio con
il percorso FP64 originale. La temperatura e tutte le soglie restano uguali.
Hamiltoniano, parametri, interazioni e formule delle derivate non cambiano.

Selezione automatica documentata
- Apple Silicon con LAPACK, percorso denso nativo già selezionato, partenza
  senza densità riutilizzabile e sistema allungato con 600--4096 orbitali.
- Riferimento neutro a guscio chiuso, 300 K, senza NN, solvente o cariche
  esterne; politica mixed_precision attiva e nessun percorso MPS richiesto.
- MATRIX_GFN2_CPU_SCC_PREDICTOR=off ripristina esplicitamente l'avvio FP64.
  Il valore predefinito è auto. Nessuna selezione dipende dal nome del caso.
I successivi aggiornamenti con densità riutilizzata rimangono in FP64.

Verifiche concluse
Dodici confronti stretti con tblite, due controlli del gradiente mediante
differenze finite, cinque regressioni TDA/spin-flip di energia, gradiente e
azione dell'Hessiano, e le verifiche di cache CAMM e commutatore sono passati.
verify_cpu_predictor.py controlla separatamente il passaggio a FP64, il
rifiuto di un overlap non fattorizzabile in FP32, e un predittore forzato a
restare attivo: lo stato FP32 viene rifiutato e il ripiego FP64 riproduce
esattamente energia e gradiente della versione senza predittore.

Glicina, 451 atomi
Il confronto è completo: tre processi nuovi per backend a 1/2/4/8 thread,
inizializzazione inclusa e cinque aggiornamenti identici per processo.
MOUSE è più rapido per inizializzazione + primo calcolo a tutti e quattro
i limiti. A otto thread: MOUSE 2.17748 s, tblite 2.33170 s; aggiornamenti
0.43766 e 0.53096 s. I dati precedenti del commit 841532b restano documentati
in stage7: 2.69009 e 2.32857 s per inizializzazione + primo calcolo a otto
thread. Le misure contaminate non entrano nelle mediane.
La campagna completa è conclusa: 144 record MOUSE con lo stesso codice
immutabile. I dodici record tblite della glicina sono stati rinnovati; gli
altri 132 record di riferimento mantengono la precedente identità esecutiva.
Non vengono riassegnati tempi fra versioni.

Tracciabilità
source_provenance.json ricostruisce le due modifiche Python sul baseline
locale e su quello dell'overlay eseguito. Il modulo del predittore è identico
alla produzione. Il C++ e il binario nativo non cambiano rispetto a stage7;
il SHA-256 del binario è 43d34818dfcf7acc4e5ae7fdaf793c3d9043cd96d7d2b941016ac1423c5edf80.
I manifest conservano l'inventario completo dell'overlay. Il vecchio modulo
privato _scc_anderson.py presente nell'inventario non viene importato, non fa
parte del pacchetto di produzione e viene escluso dal payload scientifico.
Le prove spettrali e il vecchio predittore privato senza reset della storia
non sono adottati. Non vengono usati come risultati prestazionali.
