use burn::{module::Module, tensor::Device};
use wrapnfold_model::create_model;

fn main() {
    let device = Device::flex();
    let model = create_model(&device);
    println!("{model}");
    println!("Total parameters: {}", model.num_params());
}
