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