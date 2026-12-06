# Parashikimi i palosjes së proteinave

Programi merr një **sekuencë aminoacidesh** dhe gjen mënyrën si mund të palohet në një rrjetë 2D, me **energji sa më të ulët**. Ka katër algoritme kërkimi, të krahasuar eksperimentalisht në 12 proteina me gjatësi 20 deri 64.

Projekt personal i shkruar në Python, pa asnjë bibliotekë palosjeje. Të gjithë algoritmet janë implementuar nga e para.

---

## Çfarë bën projekti

Një proteinë është një zinxhir aminoacidesh që palohet në një formë. Numri i formave të mundshme rritet shumë shpejt: për 20 aminoacide ka **387,420,489** kodime (3 në fuqinë 18), prandaj nuk mund t'i provojmë të gjitha.

Zgjidhja jonë:

1. E vendosim zinxhirin në një **rrjetë** dhe zbulojmë kur dy aminoacide bien në të njëjtin vend.
2. I japim çdo forme një **notë (energjia)**. Sa më e ulët, aq më e mirë.
3. Përdorim **katër algoritme** që kërkojnë formën me energjinë më të ulët pa i provuar të gjitha.

Shembull me katër aminoacide hidrofobike (`HHHH`):

```
Shtrirë, energjia 0          Palosur, energjia -1

H1--H2--H3--H4               H4--H3
                             :   |        (: është kontakti H1-H4)
                             H1--H2
```

Në formën e palosur, H1 dhe H4 preken në rrjetë por nuk janë fqinjë në zinxhir. Ky **kontakt** vlen -1, ndaj forma e palosur është më e mirë.

> Programi **parashikon formën** e një sekuence të dhënë. Nuk projekton sekuenca të reja.

---

## Si ta ekzekutosh

Kërkon Python 3.8+. Për grafikët: `pip install matplotlib numpy`.

| Qëllimi | Komanda |
|---|---|
| Testet automatike | `python test_basic.py` |
| Shembulli më i vogël (energji -1) | `python main.py --seq HHHH --time 1` |
| Krahasimi i katër algoritmeve në një benchmark | `python main.py --benchmark S1 --algo all --time 3` |
| Sekuenca e detyrës me imazh | `python main.py --seq ACDEFGHIKLMNPQRSTVWY --algo all --time 5 --plot out.png` |
| Me kufizime (qeliza të ndaluara) | `python main.py --benchmark S1 --time 3 --forbidden "2,1;3,1"` |
| Eksperimentet e plota | `python experiments.py --time 3 --seeds 3` |
| Kompleksiteti i matur | `python complexity.py` |
| Fotot e strukturave | `python structures.py` |
| Pamjet e kërkesave | `python visuals.py` |

Parametrat kryesorë të `main.py`: `--seq` ose `--benchmark` (sekuenca), `--length` (gjatësia), `--algo` (`sa`, `beam`, `ga`, `hybrid`, `all`), `--time` ose `--iters` (buxheti), `--seed`, `--eps-hh`, `--eps-hp`, `--eps-pp`, `--matrix` (parametrat e energjisë), `--fixed` dhe `--forbidden` (kufizime opsionale), `--plot` (imazh).

Dalja e programit përfshin strukturën, energjinë, numrin e konfigurimeve të provuara (valid dhe invalid), kohën, memorien dhe një vizatim.

---

## Si funksionon

### 1. Paraqitja e strukturës

Aminoacidi i parë është në (0,0) dhe i dyti në (1,0). Çdo aminoacid tjetër kodohet me një shkronjë:

| Shkronja | Kuptimi |
|---|---|
| `F` | vazhdo drejt |
| `L` | kthehu majtas |
| `R` | kthehu djathtas |

Një proteinë me n aminoacide kodohet me n-2 shkronja. Shembuj:

- `LL` për `HHHH` jep katrorin (0,0), (1,0), (1,1), (0,1).
- `LLL` për 5 aminoacide kthen aminoacidin e fundit te (0,0), ku është i pari. Kjo është **përplasje** dhe struktura refuzohet menjëherë (funksioni `build_coords` te `energy.py`).

Simetria e pasqyrimit hiqet duke kërkuar që kthesa e parë të jetë gjithmonë `L`.

### 2. Funksioni i energjisë

**E = E_interaction + E_collision + E_structure** (më e ulët është më mirë)

| Termi | Çfarë është | Si e kemi |
|---|---|---|
| **E_interaction** | Shuma e energjive të kontakteve (aminoacide ngjitur në rrjetë, jo fqinj në zinxhir) | Dy modele, shih më poshtë |
| **E_collision** | Penalizim për përplasje | 10 për çdo përplasje. Algoritmet i refuzojnë ose i riparojnë strukturat me përplasje, ndaj në rezultatet përfundimtare ky term është 0 |
| **E_structure** | Term kompaktësie (pesha · Rg²) | Pesha është 0 si parazgjedhje (`--compact`) |

**Dy modele për E_interaction:**

- **HP** (`H` hidrofobik, `P` polar): çdo kontakt H-H vlen -1, të tjerët 0. Përdoret për **verifikim**, sepse sekuencat benchmark S1 deri S8 kanë energji të njohura.
- **20×20** (aminoacidet e vërteta): energjia e çiftit (a, b) është
  `-s(a)·s(b) + 0.5·q(a)·q(b)`, ku s është hidrofobiciteti Kyte-Doolittle i normalizuar në [0,1] dhe q është ngarkesa (+1 për K dhe R, -1 për D dhe E). Shembuj: I-I = -1.0, K-D = -0.5 (tërheqje), K-R = +0.5 dhe D-E = +0.5 (zmbrapsje).

Matrica 20×20 është **didaktike**, jo empirike, dhe mund të zëvendësohet me `--matrix skedari.csv`.

![Matrica 20x20](results/requirements/req3_matrica.png)

*Blu është tërheqje, e kuqe është zmbrapsje, gri është asnjë efekt.*

### 3. Algoritmet

| Algoritmi | Ideja | Pse përshtatet | Skedari |
|---|---|---|---|
| **Simulated Annealing** | Ndryshon strukturën me lëvizje të vogla. Pranon një ndryshim më të keq me probabilitet e^(-dE/T), ku T zbret nga 1.5 në 0.1 | Peizazhi i energjisë ka shumë minimume lokale, dhe pranimi i hapave më të këqij lejon dalje nga to | `sa.py` |
| **Beam Search** | Ndërton zinxhirin aminoacid pas aminoacidi dhe mban vetëm B kandidatët më të mirë. Gjerësia B dyfishohet sa ka kohë | Strukturat ndërtohen hap pas hapi dhe ato me përplasje hidhen herët | `beam.py` |
| **Genetic Algorithm** | Popullatë 100, përzgjedhje me turne, kryqëzim, mutacion, riparim i përplasjeve, elitizëm | Pjesët e mira të zgjidhjeve kombinohen nga kryqëzimi | `ga.py` |
| **Hibrid** | GA me 35% të buxhetit, pastaj zgjedhja e 10 kandidatëve më të fortë, pastaj SA nga secili | Kombinon eksplorimin global të GA me rafinimin lokal të SA | `hybrid.py` |

Faza e dytë e hibridit është zgjedhje kandidatësh në stilin e beam, jo Beam Search i plotë.

### 4. Zvogëlimi i hapësirës së kërkimit

| Teknika | Ku | Efekti |
|---|---|---|
| Refuzim i hershëm i përplasjeve | `energy.py` | Ndërtimi ndalet në përplasjen e parë. Te Beam heq gjithë nënpemën |
| Cache i gjendjeve të vlerësuara | `sa.py`, `evaluator.py` | Shmang rillogaritjen e energjisë |
| Simetria e pasqyrimit | `moves.py` | Përgjysmon hapësirën |
| Gjerësia e beam-it B | `beam.py` | Maksimumi 3·B·(n-2) gjendje në vend të 3^(n-2) |
| Heqja e dublikatave në popullatë | `ga.py` | Ruan larminë |

Beam e kthen kërkimin nga eksponencial në polinomial për B fikse. Teknikat e tjera nuk e ndryshojnë rendin e kompleksitetit, por e zvogëlojnë ndjeshëm kohën praktike (p.sh. SA shmang vlerësimin e plotë për rreth 80% deri 94% të kandidatëve në benchmark-et HP).

![Hapësira e kërkimit](results/requirements/req6_hapesira.png)

### 5. Përmirësimi lokal

Lëvizjet te `moves.py`:

- **pivot**: ndryshon një shkronjë dhe rrotullon gjithë bishtin e zinxhirit
- **double**: ndryshon dy shkronja të njëpasnjëshme
- **swap**: këmben dy shkronja fqinje të ndryshme

Funksioni `repair` ndryshon vetëm lëvizjet që shkaktojnë përplasje. Çdo strukturë e re kontrollohet dhe ajo e pavlefshme refuzohet ose riparohet, ndaj strukturat mbeten gjithmonë të vlefshme.

---

## Eksperimentet

`experiments.py` ekzekuton të katër algoritmet mbi **12 proteina**:

- S1 deri S8: benchmark-e HP, gjatësi 20 deri 64
- P20: sekuenca e detyrës `ACDEFGHIKLMNPQRSTVWY` me matricën 20×20
- R30, R40, R50: sekuenca të rastësishme me aminoacide, me seed të fiksuar

Secili ekzekutim përsëritet me **3 seed-e** dhe ka të njëjtin buxhet kohe, **3 sekonda**. Memoria matet në ekzekutime të veçanta me `tracemalloc`. Gjithsej 192 ekzekutime. Rezultatet janë te folderi `results/`.

### Rezultatet

Energjia mesatare mbi 3 seed-e (më negative është më mirë). **Ref** është energjia referuese: për S1 deri S8 vlera më e mirë e njohur për sekuencën standarde, kurse për sekuencat me aminoacide nuk ka vlerë të njohur.

| Sekuenca | n | Ref | SA | Beam | GA | Hibrid |
|---|---|---|---|---|---|---|
| S1 | 20 | -9 | -9.00 | -9.00 | -9.00 | -9.00 |
| S2 | 24 | -9 | -9.00 | -9.00 | -9.00 | -9.00 |
| S3 | 25 | -8 | -7.00 | -7.00 | -7.67 | -7.00 |
| S4 | 36 | -14 | -11.67 | -12.33 | -12.00 | -12.67 |
| S5 | 48 | -23 | -18.67 | -21.00 | -19.00 | -19.33 |
| S6 | 50 | -21 | -18.33 | -19.67 | -16.00 | -18.00 |
| S7 | 60 | -36 | -28.33 | **-36.00** | -31.00 | -30.67 |
| S8 | 64 | -42 | -27.33 | **-36.00** | -27.00 | -27.33 |
| P20 | 20 | - | -2.45 | -2.50 | -2.49 | -2.43 |
| R30 | 30 | - | -2.86 | -3.24 | -2.89 | -2.95 |
| R40 | 40 | - | -5.57 | -6.17 | -5.78 | -5.38 |
| R50 | 50 | - | -5.81 | -6.77 | -6.05 | -5.64 |

![Energjia sipas gjatësisë](results/hp_energy.png)

**Gjetjet kryesore:**

1. Në proteina të shkurtra (S1, S2) të katër algoritmet arrijnë energjinë optimale.
2. Në proteina më të gjata, **Beam Search del më mirë dhe më i qëndrueshëm**. Te S7 gjeti -36 në të tre seed-et, kurse SA mbeti rreth -28.
3. SA është i paqëndrueshëm në sekuenca të gjata (devijim standard deri në 2.05 te S7).
4. **Hibridi nuk solli përmirësim të qartë** në cilësi. Del pak më mirë vetëm te S4, brenda devijimit standard.
5. Hibridi ka memorien më të ulët (rreth 0.5 deri 1.7 MB).
6. Asnjë algoritëm nuk e arrin optimumin te S8 (-42).

![Koha deri te zgjidhja më e mirë](results/hp_time_to_best.png)
![Memoria](results/hp_memory.png)
![Konvergjenca te S7](results/convergence_S7.png)

### Strukturat e parashikuara

![Katër algoritmet te S7](results/structures/S7_krahasim.png)
![Sekuenca e detyrës](results/structures/P20_krahasim.png)

Rrathët e zinj janë aminoacide hidrofobike, rrethi jeshil është aminoacidi i parë, dhe vijat e kuqe të ndërprera janë kontakte tërheqëse që e ulin energjinë.

---

## Kompleksiteti

| Algoritmi | Koha | Hapësira |
|---|---|---|
| SA | O(I·n), I = iteracione | O(n + C), C = cache (maks. 100,000) |
| Beam Search | O(B·n²) | O(B·n) |
| GA | O(G·P·n), G breza, P popullatë | O(P·n + C) |
| Kërkimi i plotë | O(3^n·n) | O(n) |

Ndërtimi i koordinatave dhe energjia për një strukturë kushtojnë O(n), sepse përdorim fjalor hash për pozicionet.

`complexity.py` mat kohën për n nga 20 në 200 dhe llogarit **eksponentin e matur** (pjerrësia log-log):

| Algoritmi | Eksponenti i matur | Teorik |
|---|---|---|
| SA | 0.85 | 1 |
| Beam | 1.16 | 2 |
| GA | 1.44 | 1 |

SA përputhet pothuajse me teorinë. Beam rritet më ngadalë se O(B·n²): shpjegim i mundshëm është se kopjimi i fjalorit bëhet në nivel C dhe termi n² nuk dominon për n deri në 200. GA ka eksponent më të lartë: shpjegim i mundshëm janë më shumë struktura me përplasje dhe riparimi për n të mëdha. Këto shpjegime janë të arsyeshme por nuk janë provuar me eksperiment të veçantë.

![Kompleksiteti](results/complexity.png)

---

## Skedarët

| Skedari | Roli |
|---|---|
| `main.py` | Pika e hyrjes: inputet, algoritmet, raporti dhe krahasimi |
| `protein.py` | Sekuenca, konvertimi HP, kufizimet opsionale |
| `energy.py` | Kodi në koordinata, zbulimi i përplasjeve, energjia |
| `matrices.py` | Matrica 20×20 dhe ngarkimi nga CSV |
| `moves.py` | Lëvizjet, simetria, struktura e rastësishme e vlefshme, riparimi |
| `sa.py`, `beam.py`, `ga.py`, `hybrid.py` | Katër algoritmet |
| `evaluator.py` | Vlerësues me cache |
| `metrics.py` | Numëruesit, koha dhe memoria |
| `visualize.py`, `structures.py`, `visuals.py` | Vizatimi, fotot dhe animacionet |
| `benchmarks.py` | Sekuencat standarde S1 deri S8 |
| `experiments.py`, `complexity.py` | Eksperimentet dhe matja e kompleksitetit |
| `test_basic.py` | Testet automatike |
| `results/` | Tabelat, grafikët dhe fotot e rezultateve |

---

## Kufizime

- Modeli është **2D** dhe i thjeshtuar. 3D do të ishte më afër realitetit, por kërkon shumë më tepër llogaritje.
- Matrica 20×20 është **didaktike**, jo empirike. Energjitë e saj kanë kuptim vetëm për krahasimin mes algoritmeve.
- Rezultatet bazohen në **3 ekzekutime me 3 sekonda** secili, ndaj vetëm ndryshimet e mëdha janë të besueshme.
- **Asnjë algoritëm nuk garanton optimumin.** Te S8 asnjëri nuk arriti -42.
- Termi **E_collision** nuk drejton kërkimin, sepse përplasjet refuzohen ose riparohen.
- Faza e dytë e hibridit është zgjedhje kandidatësh, jo Beam Search i plotë.
- Programi parashikon formën e një sekuence të dhënë dhe nuk projekton sekuenca të reja.