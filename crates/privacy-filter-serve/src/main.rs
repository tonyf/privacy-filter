mod http;

#[tokio::main]
async fn main() {
    let _ = http::crate_ready();
    println!("privacy-filter-serve");
}
