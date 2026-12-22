g++ -O2 -Wall -Wextra -std=c++17 main.cpp -luhd -lpthread -o main

./main --out-dir ./batch_v2 --psu ext6v --ant lte_std_ref_start --repeats 5