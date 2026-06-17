/*#include <iostream>
using namespace std;

int main() {
    int N;
    cin >> N;

    int A[N];
    for(int i = 0; i < N; i++){
        cin >> A[i];
    }

    bool found = false;

    for(int i = 0; i < N; i++){
        if(A[i] % 3 == 0){
            cout << A[i] << " ";
            found = true;
        }
    }

    if(!found){
        cout << -1;
    }

    return 0;
}*/

//
#include <iostream>
using namespace std;

int main() {

    int N;
    cin >> N;

    int A[N];
    for(int i = 0; i < N; i++){
        cin >> A[i];
    }

    int current = 0;
    int max_len = 0;

    for(int i = 0; i < N; i++){

        if(A[i] % 3 == 0){
            current++;
            if(current > max_len){
                max_len = current;
            }
        }
        else{
            current = 0;
        }

    }

    cout << max_len;

    return 0;
}