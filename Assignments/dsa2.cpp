#include <iostream>
#include <vector>
using namespace std;

int main() {
    
    int N;
    cin >> N;

    vector<int> H(N);
    for(int i = 0; i < N; i++){
        cin >> H[i];
    }

    long long totalWood = 0;

    while(true){

        bool removed = false;

        for(int i = 1; i < H.size()-1; i++){

            if(H[i] > H[i-1] && H[i] > H[i+1]){

                totalWood += H[i];

                H.erase(H.begin()+i);

                removed = true;
                break;
            }
        }

        if(!removed) break;
    }

    cout << totalWood;

    return 0;
}