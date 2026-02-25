function norm_errors = calculate_relative_errors(actual, predicted)
    num_outputs = size(actual, 2);
    norm_errors = zeros(num_outputs, 1);
    for i = 1:num_outputs
        norm_diff = norm(actual(:,i) - predicted(:,i));
        norm_actual = norm(actual(:,i));
        norm_errors(i) = norm_diff / norm_actual;
    end
end