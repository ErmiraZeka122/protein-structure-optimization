# Parashikimi i palosjes së proteinave

Projekt personal për parashikimin e palosjes së proteinave në një rrjetë 2D, me katër algoritme kërkimi.
Programi merr një sekuencë aminoacidesh dhe gjen strukturën me energji sa më të ulët.

## Ekzekutimi
    python test_basic.py
    python main.py --benchmark S1 --algo all --time 3

    
## Algoritmet
- **Simulated Annealing**: pranon ndonjëherë ndryshime më të këqija, me probabilitet që zvogëlohet me kohën.
- **Beam Search**: ndërton strukturën hap pas hapi dhe mban vetëm B kandidatët më të mirë.
- **Genetic Algorithm**: popullatë strukturash me kryqëzim, mutacion dhe riparim.
- **Hibrid**: GA, zgjedhje kandidatësh, pastaj SA.


## Rezultate
Në eksperimentet me 12 proteina (gjatësi 20 deri 64), të katër algoritmet arrijnë energjinë optimale në proteinat e shkurtra. Në proteinat më të gjata, Beam Search del më mirë dhe më i qëndrueshëm, ndërsa hibridi nuk solli përmirësim të qartë.

## Kufizime
- Modeli është 2D dhe i thjeshtuar.
- Matrica 20x20 është didaktike, jo empirike.
- Rezultatet bazohen në 3 ekzekutime me 3 sekonda secili.
- Asnjë algoritëm nuk garanton optimumin.