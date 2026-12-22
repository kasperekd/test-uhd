g++ -O2 -Wall -Wextra -std=c++17 main.cpp -luhd -lpthread -o main

./main --out-dir ./batch_v2 --psu ext6v --ant lte_std_ref_start --repeats 5



# После каждого нового прогона
python3 plot.py ./batch_v2 --latest --ref 000000038

# один конкретный файл
python3 plot.py ./batch_v2/b210_000000479_...csv --show

python3 plot.py ./batch_v2 --all-cards --ref 000000038