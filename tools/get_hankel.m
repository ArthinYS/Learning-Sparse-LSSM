function CAB = get_hankel(G, k, m, p)
    CABO = G(:, p+1:end);
    CAB = zeros(k*m, k*p);
    for i = 1:k
        CAB(m*(i-1)+1:m*i, :) = CABO(:, p*(i-1)+1:p*(i+k-1));
    end
end