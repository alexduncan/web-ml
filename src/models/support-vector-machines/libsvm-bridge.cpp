#include "vendor/libsvm/svm.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <malloc.h>
#include <string>
#include <vector>

namespace {

/* web-ml: begin solver progress */
int live_web_models = 0;
/* web-ml: end */
struct WebModel {
	/* web-ml: begin solver progress */
	WebModel() { ++live_web_models; }
	~WebModel() { --live_web_models; }
	/* web-ml: end */
	struct svm_model *model = nullptr;
	int feature_count = 0;
	std::vector<double> targets;
	std::vector<std::vector<svm_node>> training_nodes;
	std::vector<svm_node *> training_rows;
	std::vector<int> weight_labels;
	std::vector<double> weights;
};

std::string last_error;

void silence_libsvm(const char *) {}

int coefficient_rows(const svm_model *model)
{
	return model->param.svm_type == C_SVC || model->param.svm_type == NU_SVC
		? model->nr_class - 1
		: 1;
}

int decision_count(const svm_model *model)
{
	return model->param.svm_type == C_SVC || model->param.svm_type == NU_SVC
		? model->nr_class * (model->nr_class - 1) / 2
		: 1;
}

int probability_count(const svm_model *model)
{
	return svm_check_probability_model(model)
		? model->nr_class * (model->nr_class - 1) / 2
		: 0;
}

bool is_classifier(const svm_model *model)
{
	return model->param.svm_type == C_SVC || model->param.svm_type == NU_SVC;
}

std::vector<svm_node> make_nodes(const double *values, int columns)
{
	std::vector<svm_node> nodes;
	nodes.reserve(static_cast<size_t>(columns) + 1);
	for (int column = 0; column < columns; ++column) {
		const double value = values[column];
		if (value != 0.0) {
			svm_node node;
			node.index = column + 1;
			node.value = value;
			nodes.push_back(node);
		}
	}
	svm_node sentinel;
	sentinel.index = -1;
	sentinel.value = 0.0;
	nodes.push_back(sentinel);
	return nodes;
}

void set_error(const char *message)
{
	last_error = message ? message : "LIBSVM failed without an error message.";
}

void compact_support_vectors(WebModel *owner)
{
	svm_model *model = owner->model;
	std::size_t node_count = 0;
	for (int row = 0; row < model->l; ++row) {
		for (const svm_node *node = model->SV[row];; ++node) {
			++node_count;
			if (node->index == -1) break;
		}
	}
	if (node_count > SIZE_MAX / sizeof(svm_node)) return;
	svm_node *nodes = static_cast<svm_node *>(std::malloc(node_count * sizeof(svm_node)));
	if (!nodes) return;
	std::size_t offset = 0;
	for (int row = 0; row < model->l; ++row) {
		const svm_node *source = model->SV[row];
		model->SV[row] = nodes + offset;
		for (;;) {
			nodes[offset++] = *source;
			if (source->index == -1) break;
			++source;
		}
	}
	model->free_sv = 1;
	std::vector<double>().swap(owner->targets);
	std::vector<std::vector<svm_node>>().swap(owner->training_nodes);
	std::vector<svm_node *>().swap(owner->training_rows);
}

} // namespace

extern "C" {

/* web-ml: begin solver progress */
static webml_svm_poll_fn bridge_poll_callback = nullptr;
static int bridge_cancelled = 0;
static int bridge_poll(int calibrating, int final_call)
{
	const int flags = bridge_poll_callback ? bridge_poll_callback(calibrating, final_call) : 0;
	if (flags & 1) bridge_cancelled = 1;
	return flags;
}
int webml_svm_bridge_abi_version() { return 2; }
int webml_svm_was_cancelled() { return bridge_cancelled; }
int webml_svm_test_live_models() { return live_web_models; }
int webml_svm_test_heap_bytes() { return mallinfo().uordblks; }
/* web-ml: end */
int webml_svm_version()
{
	return LIBSVM_VERSION;
}

const char *webml_svm_last_error()
{
	return last_error.c_str();
}

int webml_svm_is_classifier(int handle)
{
	const WebModel *owner = reinterpret_cast<const WebModel *>(static_cast<uintptr_t>(handle));
	return owner && owner->model && is_classifier(owner->model);
}

int webml_svm_get_int(int handle, int field)
{
	const WebModel *owner = reinterpret_cast<const WebModel *>(static_cast<uintptr_t>(handle));
	if (!owner || !owner->model) return 0;
	const svm_model *model = owner->model;
	switch (field) {
	case 0: return model->nr_class;
	case 1: return model->l;
	case 2: return coefficient_rows(model);
	case 3: return decision_count(model);
	case 4: return is_classifier(model) ? model->nr_class : 0;
	case 5: return probability_count(model);
	case 6: return owner->feature_count;
	default: return 0;
	}
}

int webml_svm_copy_values(int handle, int field, double *destination, int length)
{
	WebModel *owner = reinterpret_cast<WebModel *>(static_cast<uintptr_t>(handle));
	if (!owner || !owner->model || !destination || length < 0) return 0;
	svm_model *model = owner->model;
	int expected = 0;
	switch (field) {
	case 0: expected = decision_count(model); break;
	case 1: expected = is_classifier(model) ? model->nr_class : 0; break;
	case 2: expected = is_classifier(model) ? model->nr_class : 0; break;
	case 3: expected = coefficient_rows(model) * model->l; break;
	case 4: expected = probability_count(model); break;
	case 5: expected = probability_count(model); break;
	default: return 0;
	}
	if (length != expected) return 0;
	for (int i = 0; i < expected; ++i) {
		switch (field) {
		case 0: destination[i] = model->rho[i]; break;
		case 1: destination[i] = model->label[i]; break;
		case 2: destination[i] = model->nSV[i]; break;
		case 3: destination[i] = model->sv_coef[i / model->l][i % model->l]; break;
		case 4: destination[i] = model->probA[i]; break;
		case 5: destination[i] = model->probB[i]; break;
		}
	}
	return 1;
}

int webml_svm_copy_support_vectors(int handle, double *destination, int length)
{
	WebModel *owner = reinterpret_cast<WebModel *>(static_cast<uintptr_t>(handle));
	if (!owner || !owner->model || !destination) return 0;
	const svm_model *model = owner->model;
	if (length != model->l * owner->feature_count) return 0;
	int offset = 0;
	for (int row = 0; row < model->l; ++row) {
		for (int column = 0; column < owner->feature_count; ++column)
			destination[offset++] = 0.0;
		for (const svm_node *node = model->SV[row]; node->index != -1; ++node)
			if (node->index > 0 && node->index <= owner->feature_count)
				destination[row * owner->feature_count + node->index - 1] = node->value;
	}
	return 1;
}

int webml_svm_fit(
	const double *features,
	const double *targets,
	int rows,
	int columns,
	int kind,
	int kernel,
	int degree,
	double gamma,
	double coef0,
	double C,
	double epsilon,
	double tolerance,
	int probability,
	int weight_count,
	const int *weight_labels,
	const double *weights,
	int live_metrics,
	webml_svm_poll_fn poll,
	webml_svm_emit_fn emit)
{
	last_error.clear();
	/* web-ml: begin solver progress */
	bridge_cancelled = 0;
	bridge_poll_callback = nullptr;
	webml_svm_set_progress(0, nullptr, nullptr);
	/* web-ml: end */
	if (!features || !targets || rows < 1 || columns < 1 || (kind != 0 && kind != 1)) {
		set_error("Training data or model kind is invalid.");
		return 0;
	}
	WebModel *owner = new WebModel();
	owner->feature_count = columns;
	owner->targets.assign(targets, targets + rows);
	owner->training_nodes.resize(static_cast<size_t>(rows));
	owner->training_rows.resize(static_cast<size_t>(rows));
	for (int row = 0; row < rows; ++row) {
		owner->training_nodes[row] = make_nodes(features + row * columns, columns);
		owner->training_rows[row] = owner->training_nodes[row].data();
	}
	if (weight_count > 0 && weight_labels && weights) {
		owner->weight_labels.assign(weight_labels, weight_labels + weight_count);
		owner->weights.assign(weights, weights + weight_count);
	}

	svm_problem problem;
	problem.l = rows;
	problem.y = owner->targets.data();
	problem.x = owner->training_rows.data();
	svm_parameter parameter{};
	parameter.svm_type = kind == 0 ? C_SVC : EPSILON_SVR;
	parameter.kernel_type = kernel;
	parameter.degree = degree;
	parameter.gamma = gamma;
	parameter.coef0 = coef0;
	parameter.cache_size = 100.0;
	parameter.eps = tolerance;
	parameter.C = C;
	parameter.nr_weight = static_cast<int>(owner->weight_labels.size());
	parameter.weight_label = owner->weight_labels.empty() ? nullptr : owner->weight_labels.data();
	parameter.weight = owner->weights.empty() ? nullptr : owner->weights.data();
	parameter.nu = 0.5;
	parameter.p = epsilon;
	parameter.shrinking = 1;
	parameter.probability = probability ? 1 : 0;

	const char *problem_error = svm_check_parameter(&problem, &parameter);
	if (problem_error) {
		set_error(problem_error);
		delete owner;
		return 0;
	}
	svm_set_print_string_function(silence_libsvm);
	/* web-ml: begin solver progress */
	bridge_poll_callback = poll;
	webml_svm_set_progress(live_metrics, bridge_poll, emit);
	/* web-ml: end */
	owner->model = svm_train(&problem, &parameter);
	/* web-ml: begin solver progress */
	webml_svm_set_progress(0, nullptr, nullptr);
	bridge_poll_callback = nullptr;
	/* web-ml: end */
	if (!owner->model) {
		set_error("LIBSVM could not train the requested model.");
		delete owner;
		return 0;
	}
	compact_support_vectors(owner);
	return static_cast<int>(reinterpret_cast<uintptr_t>(owner));
}

int webml_svm_predict(
	int handle,
	const double *features,
	int rows,
	int columns,
	double *predictions,
	double *decision_values,
	double *probabilities)
{
	WebModel *owner = reinterpret_cast<WebModel *>(static_cast<uintptr_t>(handle));
	if (!owner || !owner->model || !features || !predictions || columns != owner->feature_count || rows < 0)
		return 0;
	svm_model *model = owner->model;
	const int decisions = decision_count(model);
	const int classes = is_classifier(model) ? model->nr_class : 0;
	const bool use_probability = probabilities && svm_check_probability_model(model);
	if (!use_probability && !decision_values) return 0;
	for (int row = 0; row < rows; ++row) {
		std::vector<svm_node> nodes = make_nodes(features + row * columns, columns);
		if (use_probability)
			predictions[row] = svm_predict_probability(model, nodes.data(), probabilities + row * classes);
		else
			predictions[row] = svm_predict_values(model, nodes.data(), decision_values + row * decisions);
	}
	return 1;
}

int webml_svm_import(
	int kind,
	int feature_count,
	int nr_class,
	int support_count,
	int kernel,
	int degree,
	double gamma,
	double coef0,
	double C,
	double epsilon,
	double tolerance,
	int probability,
	const double *support_vectors,
	const double *coefficients,
	const double *rho,
	const double *labels,
	const double *n_support,
	const double *probA,
	const double *probB)
{
	last_error.clear();
	if ((!support_vectors && support_count > 0) || (!coefficients && support_count > 0) || !rho ||
		feature_count < 1 || support_count < 0 || (support_count == 0 && kind != 1) ||
		(kind != 0 && kind != 1)) {
		set_error("Serialized model state is invalid.");
		return 0;
	}
	WebModel *owner = new WebModel();
	owner->feature_count = feature_count;
	owner->model = static_cast<svm_model *>(std::calloc(1, sizeof(svm_model)));
	if (!owner->model) {
		delete owner;
		set_error("Unable to allocate LIBSVM model state.");
		return 0;
	}
	svm_model *model = owner->model;
	model->param.svm_type = kind == 0 ? C_SVC : EPSILON_SVR;
	model->param.kernel_type = kernel;
	model->param.degree = degree;
	model->param.gamma = gamma;
	model->param.coef0 = coef0;
	model->param.C = C;
	model->param.p = epsilon;
	model->param.eps = tolerance;
	model->param.probability = probability ? 1 : 0;
	model->param.shrinking = 1;
	model->nr_class = kind == 0 ? nr_class : 2;
	model->l = support_count;
	model->free_sv = 1;
	const int coef_rows = kind == 0 ? model->nr_class - 1 : 1;
	const int pair_count = kind == 0 ? model->nr_class * (model->nr_class - 1) / 2 : 1;
	const int allocated_support_count = support_count > 0 ? support_count : 1;
	model->SV = static_cast<svm_node **>(std::calloc(allocated_support_count, sizeof(svm_node *)));
	model->sv_coef = static_cast<double **>(std::calloc(coef_rows, sizeof(double *)));
	model->rho = static_cast<double *>(std::malloc(sizeof(double) * pair_count));
	const size_t node_stride = static_cast<size_t>(feature_count) + 1;
	svm_node *node_data = support_count > 0
		? static_cast<svm_node *>(std::malloc(sizeof(svm_node) * node_stride * support_count))
		: nullptr;
	if (!model->SV || !model->sv_coef || !model->rho || (support_count > 0 && !node_data)) {
		if (node_data) std::free(node_data);
		model->free_sv = 0;
		svm_free_and_destroy_model(&owner->model);
		delete owner;
		set_error("Unable to allocate LIBSVM model arrays.");
		return 0;
	}
	for (int row = 0; row < support_count; ++row) {
		model->SV[row] = node_data + row * node_stride;
		for (int column = 0; column < feature_count; ++column) {
			svm_node &node = model->SV[row][column];
			node.index = column + 1;
			node.value = support_vectors[row * feature_count + column];
		}
		model->SV[row][feature_count].index = -1;
		model->SV[row][feature_count].value = 0.0;
	}
	for (int row = 0; row < coef_rows; ++row) {
		model->sv_coef[row] = static_cast<double *>(std::malloc(sizeof(double) * allocated_support_count));
		if (!model->sv_coef[row]) {
			model->nr_class = row + 1;
			svm_free_and_destroy_model(&owner->model);
			delete owner;
			set_error("Unable to allocate LIBSVM coefficient arrays.");
			return 0;
		}
		if (support_count > 0)
			std::memcpy(model->sv_coef[row], coefficients + row * support_count, sizeof(double) * support_count);
	}
	std::memcpy(model->rho, rho, sizeof(double) * pair_count);
	if (kind == 0) {
		model->label = static_cast<int *>(std::malloc(sizeof(int) * model->nr_class));
		model->nSV = static_cast<int *>(std::malloc(sizeof(int) * model->nr_class));
		if (!model->label || !model->nSV) {
			svm_free_and_destroy_model(&owner->model);
			delete owner;
			set_error("Unable to allocate LIBSVM class metadata.");
			return 0;
		}
		for (int i = 0; i < model->nr_class; ++i) {
			model->label[i] = static_cast<int>(labels[i]);
			model->nSV[i] = static_cast<int>(n_support[i]);
		}
	}
	if (probability && kind == 0) {
		model->probA = static_cast<double *>(std::malloc(sizeof(double) * pair_count));
		model->probB = static_cast<double *>(std::malloc(sizeof(double) * pair_count));
		if (!model->probA || !model->probB) {
			svm_free_and_destroy_model(&owner->model);
			delete owner;
			set_error("Unable to allocate LIBSVM probability metadata.");
			return 0;
		}
		std::memcpy(model->probA, probA, sizeof(double) * pair_count);
		std::memcpy(model->probB, probB, sizeof(double) * pair_count);
	}
	return static_cast<int>(reinterpret_cast<uintptr_t>(owner));
}

void webml_svm_destroy(int handle)
{
	WebModel *owner = reinterpret_cast<WebModel *>(static_cast<uintptr_t>(handle));
	if (!owner) return;
	if (owner->model) svm_free_and_destroy_model(&owner->model);
	delete owner;
}

} // extern "C"
