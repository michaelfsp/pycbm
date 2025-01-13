```mermaid
flowchart TB

%% --- Define Mermaid styling (optional) ---
classDef hyperparam fill:#bbf,stroke:#000,stroke-width:1px,color:#000
classDef randvar   fill:#dfd,stroke:#000,stroke-width:1px,color:#000
classDef obs       fill:#fdd,stroke:#000,stroke-width:1px,color:#000

%% --- Top-level hyperparameters ---
subgraph Hyperparams ["Top-level hyperparameters"]
    alpha["$$\\alpha$$: Dirichlet param"]:::hyperparam
    param["$$(a_0,\\,b,\\,v,\\,s)$$: Normal-Gamma param"]:::hyperparam
end

%% --- Mixture weights ---
m["$$m\\sim\\mathrm{Dir}(\\alpha)$$"]:::randvar
alpha --> m

%% --- Plate over k=1..K ---
subgraph Plate_K ["Plate over $$k=1\\dots K$$"]
    mu_k["$$\\mu_k\\sim\\mathcal{N}(\\cdot)$$"]:::randvar
    T_k["$$T_k=\\mathrm{diag}(\\cdot)$$"]:::randvar
    
    param --> mu_k
    param --> T_k
end

m --> Plate_K

%% --- Plate over n=1..N ---
subgraph Plate_N ["Plate over $$n=1\\dots N$$"]
    z_n["$$z_n\\sim\\mathrm{Multinomial}(m)$$"]:::randvar
    h_kn["$$h_{kn}\\sim\\mathcal{N}(\\mu_k,\\,T_k^{-1})$$"]:::randvar
    x_n["$$x_n\\sim p(x_n\\mid h_{kn},\\,M_k)$$"]:::obs

    m --> z_n
    mu_k --> h_kn
    T_k --> h_kn
    z_n --> h_kn
    h_kn --> x_n
end

Plate_K --> Plate_N
```
